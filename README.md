# EPD Inventory — fixed website

This bundle fixes the previous upload/304 problems and adds a safer local storage layer.

## Run

```powershell
cd EPD_inventory_fixed_site
py -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/

## Important

- Uploads return JSON directly. No 303 redirect is used for PDF upload.
- API responses are explicitly `no-store` to prevent browser cache/304 confusion.
- PDFs are streamed to disk and SHA-256 is calculated in the same pass.
- Parsing happens in a bounded background thread pool.
- Duplicate PDFs are detected by SHA-256 and are not reprocessed.
- Existing `storage/inventory.csv` is migrated into SQLite on first run if the SQLite database does not already contain documents.
- The EPD parser is kept separate as `EPD_reader.py`.


### Whole-life totals used in the inventory

The GWP, EPR and EPNR columns on the inventory page are whole-life A–D comparison totals. A consolidated A1–A3 value is used instead of separately adding A1/A2/A3. For scenario variants (for example C/L and C/I, or D/L and D/I), only the variant with the largest absolute value is included for that base module; its original sign is preserved. Explicit TOTAL rows are ignored to avoid double-counting.


### Desktop notifications
Use the “Enable desktop notifications” button on the dashboard. Keep the dashboard open while processing runs; when a queued/processing document changes to processed or error, the app shows an in-page toast and a browser/OS desktop notification when permission is granted.

### Manual LCA data
The EPD detail page contains a Manual Data editor for GWP-total, EPR and EPNR. It supports modules such as A1-A3, A4, C/L, C/I, D/L and D/I and stores manual values with method `manual`.

### Number formatting
Displayed values use up to 4 digits after the decimal point.


### A1/A2/A3 display rule

The product-specific LCA matrix and chart preserve the module structure reported by the source EPD. When an EPD reports separate A1, A2 and A3 values, the UI displays A1, A2 and A3 separately and does not invent an A1–A3 row by summing them. A consolidated A1–A3 row is shown only when it is actually reported by the source. Whole-life comparison totals still use a reported A1–A3 value when available; otherwise the production-stage subtotal is A1+A2+A3.


### Inventory comparison A1–A3

On the INDEX lifecycle comparison heatmap, the A1–A3 column is intentionally a derived value: A1 + A2 + A3. This is a comparison value for the inventory. The product detail page preserves the phase structure reported by the source EPD and may show a native consolidated A1–A3 value separately.
