"""Portable per-clip checkpoints, fenced to the current worker attempt."""
import hashlib
import json
import os
import re
from pathlib import Path

from . import db, storage

FORMAT = 1

_CLIP_FILE_RE = re.compile(r'clip_\d{3,4}(?:\.stats)?\.json')
_ALLOWED_CHECKPOINT_RE = re.compile(
    r'(?:clip_\d{3,4}(?:\.stats)?\.json|error_clips_qa\.json|tracking/[A-Za-z0-9._-]+\.json)'
)


def _is_safe_checkpoint_name(name: str) -> bool:
    if not _ALLOWED_CHECKPOINT_RE.fullmatch(name):
        return False
    if '..' in name.split('/') or name.startswith('/'):
        return False
    return True


def pipeline_hash():
    import courtside
    root = Path(courtside.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def restore(job, work: Path, source_etag: str):
    context = {'format': FORMAT, 'job_id': str(job['id']), 'source_etag': source_etag,
               'options': job['options'], 'pipeline': pipeline_hash()}
    (work / 'checkpoint-context.json').write_text(json.dumps(context))
    key = job.get('checkpoint_key')
    if not key:
        return
    # Do not trust a modified database pointer to escape this job's prefix.
    prefix = f"checkpoints/{job['account_id']}/{job['id']}/"
    if not key.startswith(prefix):
        raise RuntimeError('Invalid checkpoint location')
    response = storage.client().get_object(Bucket=storage.bucket(), Key=key)
    try:
        raw = response['Body'].read(20 * 1024 * 1024 + 1)
    finally:
        response['Body'].close()
    if len(raw) > 20 * 1024 * 1024:
        raise RuntimeError('Checkpoint too large')
    checkpoint = json.loads(raw)
    if checkpoint['context'] != context:
        return  # source/options/code changed; do not reuse incompatible results
    out = work / 'out'
    out.mkdir(exist_ok=True)
    out_resolved = out.resolve()
    for name, value in checkpoint['files'].items():
        if not _is_safe_checkpoint_name(name):
            raise RuntimeError('Invalid checkpoint filename')
        target = (out / name).resolve()
        if out_resolved not in target.parents:
            raise RuntimeError('Invalid checkpoint filename')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value))


def save(out: Path):
    context = json.loads((out.parent / 'checkpoint-context.json').read_text())
    files = {}
    for path in sorted(out.glob('clip_*.json')):
        if _CLIP_FILE_RE.fullmatch(path.name):
            try:
                files[path.name] = json.loads(path.read_text())
            except ValueError:
                continue
    qa_path = out / 'error_clips_qa.json'
    if qa_path.is_file():
        try:
            files['error_clips_qa.json'] = json.loads(qa_path.read_text())
        except ValueError:
            pass
    tracking_dir = out / 'tracking'
    if tracking_dir.is_dir():
        for path in sorted(tracking_dir.glob('*.json')):
            rel = f'tracking/{path.name}'
            if _is_safe_checkpoint_name(rel):
                try:
                    files[rel] = json.loads(path.read_text())
                except ValueError:
                    continue
    if not files:
        return
    jid, attempt, wid = os.environ['COURTSIDE_JOB_ID'], int(os.environ['COURTSIDE_JOB_ATTEMPT']), os.environ['COURTSIDE_JOB_WORKER']
    with db.conn() as c:
        row = c.execute("SELECT account_id FROM jobs WHERE id = %s AND worker_id = %s AND attempts = %s AND status = 'running' AND NOT cancel_requested",
                        (jid, wid, attempt)).fetchone()
    if not row:
        return
    # Never overwrite a checkpoint another attempt might be restoring.
    body = json.dumps({'context': context, 'files': files}).encode()
    key = f"checkpoints/{row['account_id']}/{jid}/attempt-{attempt}/{hashlib.sha256(body).hexdigest()}.json"
    storage.client().put_object(Bucket=storage.bucket(), Key=key, Body=body, ContentType='application/json')
    with db.conn() as c:
        c.execute("""UPDATE jobs SET checkpoint_key = %s WHERE id = %s AND worker_id = %s
            AND attempts = %s AND status = 'running' AND NOT cancel_requested""", (key, jid, wid, attempt))
