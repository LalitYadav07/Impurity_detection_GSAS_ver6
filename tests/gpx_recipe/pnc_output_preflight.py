"""Bounded CI output/identity probe. No scientific imports or calculations."""
import json
import os
from pathlib import Path
import stat
import sys


def check(root, expected_uid, expected_gid):
    root = Path(root)
    if (type(expected_uid) is not int or type(expected_gid) is not int
            or not 0 <= expected_uid < 2**31 or not 0 <= expected_gid < 2**31):
        raise ValueError('Explicit runner UID/GID required')
    st = root.lstat()
    record = dict(schema='radar-PNC-output-identity/v1', uid=os.getuid(), gid=os.getgid(),
        expected_uid=expected_uid, expected_gid=expected_gid,
        output_uid=st.st_uid, output_gid=st.st_gid, output_mode=oct(stat.S_IMODE(st.st_mode)),
        writeable=False, scientific_imports=0, native_calls=0)
    probe = root/'pnc-write-probe'; created = False
    try:
        if root.is_symlink() or not root.is_dir():
            raise ValueError('Owned ordinary output directory required')
        if record['uid'] != expected_uid or record['gid'] != expected_gid:
            raise ValueError('Container does not run as the declared host runner')
        with probe.open('xb') as stream:
            created = True; stream.write(b'PNC output write probe\n'); stream.flush(); os.fsync(stream.fileno())
        if probe.read_bytes() != b'PNC output write probe\n':
            raise ValueError('Output probe readback differs')
        record['writeable'] = True
        configured = root/'image-config-user.json'
        if configured.is_file():
            if configured.stat().st_size > 4096: raise ValueError('Oversized image user metadata')
            record['image_config_user'] = json.loads(configured.read_text())
        (root/'OUTPUT-IDENTITY.json').write_text(json.dumps(record, indent=2, sort_keys=True)+'\n')
        return record
    except BaseException as error:
        record['error'] = dict(type=type(error).__name__, message=str(error))
        print(json.dumps(record, sort_keys=True), flush=True)
        raise
    finally:
        if created: probe.unlink()


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('pnc_output_preflight.py OUTPUT-DIRECTORY EXPECTED-UID EXPECTED-GID')
    print(json.dumps(check(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])), sort_keys=True))
