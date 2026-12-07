"""Bounded, read-only labels for explicitly supported reduction folders."""
from pathlib import Path
import os


def describe_folders(options, resolve, *, limit=1000):
    """Inspect only immediate regular .gsa entries; no recursion or symlinks.

    Counts are discovery hints, not proof of product or profile compatibility.
    """
    result = []
    for option in options:
        relative = Path(option['value'])
        path = Path(resolve(option['value']))
        try:
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Folder option must be relative to the IPTS')
            anchor = path
            for _ in relative.parts:anchor = anchor.parent
            current = anchor
            linked = False
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    linked = True
                    break
            if linked:
                detail = 'folder link not inspected'
            else:
                count, scanned, example, truncated = 0, 0, '', False
                with os.scandir(path) as entries:
                    for entry in entries:
                        if scanned >= limit:
                            truncated = True
                            break
                        scanned += 1
                        if entry.name.lower().endswith('.gsa') and entry.is_file(follow_symlinks=False):
                            count += 1
                            if not example:example = entry.name
                detail = f"{'at least ' if truncated else ''}{count} candidate .gsa file(s)"
                if truncated:detail += f' in first {limit} entries'
                if example:detail += f' · e.g. {example}'
        except PermissionError:
            detail = 'permission denied'
        except (FileNotFoundError, NotADirectoryError):
            detail = 'folder unavailable'
        except OSError:
            detail = 'folder could not be read'
        result.append({**option, 'title': f"{option['title']} · {option['value']} · {detail}"})
    return result
