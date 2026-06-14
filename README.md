# Pokemon Card Classifier

Krótkie repozytorium do trenowania i ewaluacji modeli klasyfikujących rodzaje kart Pokemon.

## Wymagania

Zainstaluj zależności z pliku:

```bash
pip install -r requirements.txt
```

## Dataset

Dane nie są dołączone do repozytorium z powodu rozmiaru.
Pobierz je z Kaggle:

https://www.kaggle.com/datasets/ltihium123/pokemon-dataset

Umieść rozpakowany zestaw danych w katalogu:

```text
data/raw/
```

## Uruchomienie

- Trenowanie i ewaluacja sieci CNN:

```bash
python Pokemon_CNN/final.py
```

- Trenowanie i ewaluacja ResNet18:

```bash
python Pokemon_ResNet18/final.py
```

- Trenowanie klasyfikatora Random Forest na cechach z ResNet18:

```bash
python Pokemon_RandomForest/final.py
```

- Porównanie wyników modeli:

```bash
python model_comparisons/compare_models.py
```

## Wyniki

Skrypty zapisują wyniki i modele do katalogów `outputs_*` w odpowiednich podfolderach. Możesz również sprawdzić wygenerowane raporty i macierze pomyłek w podkatalogach `eval`.
