# Вариант 3. Данные

[Credit Card Fraud Detection 2026 на Kaggle](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026) · CC0: Public Domain.

Файл `credit_card_fraud_2026.csv` из комплекта ЛР № 6 совпадает с CSV из архива Kaggle по SHA-256. В нём 20 000 строк и 26 столбцов. Метка `is_fraud` равна 1 для мошеннических транзакций и 0 для обычных.

Из корня проекта запустите `python src/download_data.py --variant V3`. Скрипт проверяет существующий CSV в data/ либо загружает его с Kaggle. При недоступности Kaggle используйте `python src/download_data.py --variant V3 --file "путь/credit_card_fraud_2026.csv"`. Другая версия файла не принимается.

SHA-256: `4e32b1ad4880cae452d1f2e5aa53224d38eb913c185455c00a3759df5eb3da61`

По условиям задания CSV и результаты с примерами исходных строк в Git не добавляются.
