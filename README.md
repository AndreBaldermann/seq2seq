# Einfacher Seq2Seq-Converter (Lernbeispiel)

Dieses Repo enthält `simple_seq2seq.py`: ein **minimales** Seq2Seq-Beispiel in reinem Python (Standardbibliothek), damit man den Ablauf schnell versteht.

## Was passiert Schritt für Schritt?

1. **Tokenisierung (hier: einzelne Zeichen)**
   - Jedes Zeichen bekommt eine Zahl (ID).
2. **Encoder**
   - Liest die Eingabe von links nach rechts.
   - Baut daraus einen versteckten Zustand (`context`).
3. **Decoder**
   - Startet mit dem `context` und dem Start-Token `^`.
   - Erzeugt Zeichen für Zeichen eine Ausgabe.
   - Stoppt beim End-Token `$` oder bei `max_len`.

## Starten

```bash
python3 simple_seq2seq.py
```

## Wichtiger Hinweis

- Das Modell ist **nicht trainiert** (zufällige Gewichte).
- Daher ist die Ausgabe inhaltlich meist "Quatsch".
- Ziel ist nur: den **Mechanismus** von Seq2Seq verständlich zeigen.
