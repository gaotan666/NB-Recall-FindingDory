"""Prepare an independent Submission 4 workspace from the full local archive."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve()
    output = args.out.expanduser().resolve()
    repo = Path(__file__).resolve().parents[1]
    if output.exists() or output.is_relative_to(repo) or output.is_relative_to(archive):
        parser.error('Output must be a new directory outside the repository and archive.')
    required = ['归档清单.json', 'data', 'models', 'envs', 'reports/submission4/HL-SR/prediction_manifest.json']
    missing = [name for name in required if not (archive / name).exists()]
    if missing:
        parser.error('Full archive is missing: ' + ', '.join(missing))
    archive_manifest = json.loads((archive / '归档清单.json').read_text())
    if archive_manifest.get('name') != '提交4':
        parser.error('This repository requires the full 提交4 archive.')
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['cp', '-a', '--reflink=auto', '--', str(archive), str(output)], check=True)
    for name in ['scripts', 'nb_recall', 'configs', '视频记录员']:
        shutil.copytree(repo / name, output / name, dirs_exist_ok=True)
    revision = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True)
    info = {'source_archive': str(archive), 'code_commit': revision.stdout.strip() or None}
    (output / 'REPRODUCTION_WORKSPACE.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(f'Workspace prepared: {output}')


if __name__ == '__main__':
    main()
