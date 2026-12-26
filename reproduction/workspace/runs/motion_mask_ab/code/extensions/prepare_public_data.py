"""Verify official RoNIN ZIPs and extract the benchmark sequences without private inputs."""
import argparse
import hashlib
import shutil
import subprocess
import zipfile
from pathlib import Path

# The upstream training list contains this session, absent from all four deposited ZIP indexes.
UNRELEASED_TRAIN_SESSION = 'a007_3'

CHECKSUMS = {
    'train_dataset_1.zip': 'c82c393e68bf6c9f8c6e82cf61de2e7e6b61b947996b52694091dc43192b1696',
    'train_dataset_2.zip': '7a8a8a33faef14d157547cdf5c8cec9e7cffb801c06ec5478f5a61ea0fbf7780',
    'unseen_subjects_test_set.zip': 'd518eb150f5d44f74c56ce4b05e671cb73e507fcf6fc1ebcf7f1116bcd93bbb9',
    'seen_subjects_test_set.zip': 'f4bd63448dc370f66bf780ff5c2a375462d7bcae51c616cd1a81d1d26aeeb94f',
}


DEPOSIT = 'https://www.frdr-dfdr.ca/repo/files/8/published/publication_538/submitted_data'


def fetch(url: str, destination: Path) -> None:
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.part')
    subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--continue-at', '-',
                    '--output', str(partial), url], check=True)
    partial.replace(destination)


def prepare(archive, output, wanted):
    digest = hashlib.sha256()
    with archive.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != CHECKSUMS[archive.name]:
        raise ValueError(f'Incomplete or corrupt archive: {archive}')

    with zipfile.ZipFile(archive) as recordings:
        for member in recordings.infolist():
            path = Path(member.filename)
            if path.name not in ('info.json', 'data.hdf5') or path.parent.name not in wanted:
                continue
            target = output / path.parent.name / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + '.part')
            with recordings.open(member) as source, partial.open('wb') as dest:
                shutil.copyfileobj(source, dest)
            partial.replace(target)
    print(f'Verified and extracted {archive.name}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/public'))
    parser.add_argument('--download', action='store_true', help='fetch the official research data with curl')
    args = parser.parse_args()
    if args.download:
        fetch(f'{DEPOSIT}/LICENSE.txt', args.root / 'LICENSE.txt')
        fetch(f'{DEPOSIT}/CITATION.txt', args.root / 'CITATION.txt')
    lists = Path(__file__).resolve().parents[1] / 'lists'
    wanted = set()
    for split in ('train', 'val', 'test_seen', 'test_unseen'):
        wanted.update((lists / f'list_{split}.txt').read_text().split())
    wanted.discard(UNRELEASED_TRAIN_SESSION)
    output = args.root / 'sequences'
    for filename in CHECKSUMS:
        archive = args.root / 'archives' / filename
        if args.download:
            fetch(f'{DEPOSIT}/Data/{filename}', archive)
        prepare(archive, output, wanted)
    missing = [s for s in sorted(wanted) if not all((output / s / f).is_file()
               for f in ('info.json', 'data.hdf5'))]
    if missing:
        raise SystemExit(f'Missing listed recordings: {missing}')
