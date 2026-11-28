"""Read an explicitly selected, separately identity-verified native template asset."""
import json
from pathlib import Path


def read_native_template(path):
    path = Path(path)
    if path.suffix == '.json':
        value = json.loads(path.read_text(encoding='utf-8'))
        template = value.get('chat_template') if isinstance(value, dict) else None
    elif path.suffix == '.jinja':
        template = path.read_bytes().decode('utf-8')
    else:
        raise ValueError('Unsupported native chat template format: ' + path.suffix)
    if not isinstance(template, str) or not template.strip():
        raise ValueError('Reference Chat template missing or empty')
    return template
