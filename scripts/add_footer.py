"""Add the 'built by' footer text to both language files (keeps existing translations)."""
import json

NEW = {
    "app/i18n_en.json": {"built_by": "Built by Sylver Muhirwa"},
    "app/i18n_rw.json": {"built_by": "Byakozwe na Sylver Muhirwa"},
}

for path, texts in NEW.items():
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for key, text in texts.items():
        data["ui"].setdefault(key, text)        # does nothing if the key already exists
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("Updated", path)