# Data notes

Things found while loading the data. Keep adding to this.

## FDA approval is not launch

The biggest one. Generics are often approved years before they can launch,
because of patent settlements with the brand.

| Drug | First generic approved | Actually launched |
|---|---|---|
| Lurasidone (Latuda) | Jan 2019 | Feb 2023 |
| Ticagrelor (Brilinta) | Sep 2018 | 2025 |
| Apixaban (Eliquis) | Dec 2019 | not yet (expected 2028) |

So the launch date has to come from prices: the first week a generic NDC for
that market shows up in NADAC.

## Price erosion is brutal for crowded launches

Lurasidone 40 mg, median NADAC per tablet:

| Quarter | Brand | Generic |
|---|---|---|
| Q1 2023 | $45.35 | - |
| Q2 2023 | $45.25 | $0.35 |
| Q4 2026 | $46.92 | $0.21 |

Generic price was under 1% of brand within the first quarter. Nine generic
sponsors were approved within 12 months. The brand price didn't move at all.

## Drugs@FDA

- Market = ingredient + form;route. Strengths are merged.
- Form text is inconsistent ("CAPSULE; ORAL" vs "CAPSULE;ORAL"); normalised.
- Salt names are kept (metoprolol tartrate ≠ metoprolol succinate).
- ~50 markets a year get their first generic approval.
- Tentative approvals (TA) before first entry = competitors waiting in line.

## NADAC

- 1.2-1.6 M rows a year, weekly, ~28-33 k NDCs.
- 2013 file only covers Nov-Dec 2013.
- `classification_for_rate_setting`: B = brand, G = generic, B-ANDA = brand-name
  generic.
- NDC needs zero-padding to 11 digits.

## Medicare Part D

- Geography & Drug file: keep `Prscrbr_Geo_Lvl == "National"` (~3.5 k rows/yr).
- Spending by Drug file covers 2020-2024 in one wide table.
- Both use brand name + generic name, not NDC, so joining to FDA needs name
  matching.

## fda.gov downloads

fda.gov rejects scripted downloads. The two FDA zips are saved by hand from a
browser.
