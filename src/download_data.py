"""Загрузка проверенной копии V3 с Kaggle или из файла преподавателя."""
import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile, BadZipFile

TARGET = Path(__file__).resolve().parents[1] / 'data' / 'credit_card_fraud_2026.csv'
DIGEST = '4e32b1ad4880cae452d1f2e5aa53224d38eb913c185455c00a3759df5eb3da61'
URL = 'https://www.kaggle.com/api/v1/datasets/download/uditjain13/credit-card-fraud-detection-2026'


def download():
    with urlopen(URL, timeout=60) as response:
        payload = response.read(10_000_000)
    with ZipFile(io.BytesIO(payload)) as archive:
        if archive.getinfo(TARGET.name).file_size > 5_000_000:
            raise ValueError('Размер CSV отличается от версии задания')
        return archive.read(TARGET.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['V3'], required=True)
    parser.add_argument('--file', type=Path)
    args = parser.parse_args()
    source = args.file or TARGET
    try:
        data = source.read_bytes() if args.file or TARGET.exists() else download()
    except (OSError, KeyError, ValueError, BadZipFile) as exc:
        parser.error(f'{exc}. Используйте --file "путь/credit_card_fraud_2026.csv"')
    if hashlib.sha256(data).hexdigest() != DIGEST:
        parser.error('SHA-256 отличается. Используйте исходный CSV из задания.')
    if source.resolve() != TARGET.resolve() or not TARGET.exists():
        TARGET.parent.mkdir(exist_ok=True)
        if TARGET.exists():
            parser.error('Файл уже существует. Проверьте содержимое data/.')
        with TARGET.open('xb') as f:
            f.write(data)
    print('V3. Контрольная сумма совпала. Данные готовы к работе.')
