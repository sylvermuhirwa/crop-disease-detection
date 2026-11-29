"""Add the data-credit notice to both language files (keeps existing translations)."""
import json

TEXT = ("Non-commercial research prototype. Trained on the Cassava Leaf Disease Classification "
        "competition data (Makerere University and NaCRRI, Uganda). The app code does not save your photos.")

for path in ["app/i18n_en.json", "app/i18n_rw.json"]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data["ui"].setdefault("data_credit", TEXT)       # does nothing if the key already exists
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("Updated", path)