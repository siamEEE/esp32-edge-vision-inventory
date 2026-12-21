# Edge inventory: 14-class collection and training update

This is a NEW folder, independent of EdgeInventory_V3. Keep the old working six-class firmware, model and dashboard. Reuse the exact same USB camera framing, preprocessing, COM3, dataset directories and CNN architecture. No need to flash the ESP32 for data collection.

## Start (regular PowerShell)

Stop old viewer with Ctrl+C and close any IDF monitor. Download the ZIP to Downloads.

    Expand-Archive -LiteralPath "$HOME\Downloads\EdgeInventory_14.zip" -DestinationPath "D:\Dev\electronics_tinyml"
    cd D:\Dev\electronics_tinyml\EdgeInventory_14
    $py = "D:\Dev\electronics_yolo\.venv\Scripts\python.exe"
    & $py .\collect_usb.py --port COM3 --data "$HOME\Downloads\tinyML_Data"

Open http://127.0.0.1:8768 if not opened automatically. Refresh old browser tab. Manual Save current image is unchanged. Dropdown is now grouped into five circuit states and nine component/inspection states. The installed six-class model remains active for now, so its predictions need not match newly captured labels. The evaluation button only records classes present in the running model; use Save current image for data acquisition.

## Exact classes

Five circuit states (unpowered):
- LED_OK: complete LED reference.
- LED_MISSING_RESISTOR: remove only resistor.
- LED_MISSING_LED: restore resistor, remove only LED.
- LED_MISSING_GROUND: restore LED, remove only black return jumper.
- RC_OK: complete RC reference with resistor, electrolytic capacitor and both jumpers.

Nine inspection/component states:
- NO_BREADBOARD: background only.
- EMPTY_BREADBOARD: bare solderless board.
- RESISTOR: one loose resistor.
- IC_CHIP: one loose DIP IC.
- LED: one loose LED.
- POTENTIOMETER: one loose potentiometer.
- SEVEN_SEGMENT_DISPLAY: one loose 7-segment display.
- PROTOTYPE_BOARD: one loose perforated prototyping board (not a solderless breadboard).
- ELECTROLYTIC_CAPACITOR: one loose large 470 uF capacitor used in the YOLO demo.

Use previous Circuit_Capture_Guide.png for the LED and RC reference layouts; ignore removed classes (missing supply jumper and RC faults). Use the same occupied section of your actual breadboard as yesterday. Keep all parts visible in the green square and circuit positions consistent. Remove one part at a time; restore all parts before making a different fault. No powered circuits; visible assembly states only, not electrical continuity/ground/capacitance testing. Match board orientation, crop size, lighting and camera angle across the board classes; the missing part should be the distinguishing feature. For loose parts, fill the crop sufficiently while staying focused. Use small rotations and modest lighting/zoom variation.

## Data schedule

New session defaults: train_b, val_b, test_b. Progress includes train_a and val_a counts. Previous test_a photographs are retained but excluded from the fresh test target and default final evaluation. For each class aim for 20 train total, 5 val total and 5 *new* test_b images. Existing six classes have 8/3/3 from last night, so need 12 new train + 2 new val + 5 fresh test images per class. Newly added classes need 20+5+5. Total remaining assuming original 84 JPEGs = 354. Capture the fallback classes first: all 5 circuit states, plus NO_BREADBOARD, EMPTY_BREADBOARD, IC_CHIP, LED, POTENTIOMETER. That's 10 classes, adding four new states to the existing six. Then capture four new loose component classes (RESISTOR, SEVEN_SEGMENT_DISPLAY, PROTOTYPE_BOARD, ELECTROLYTIC_CAPACITOR). Train all before selecting validation and testing; rebuild/reposition to take different views. If time is tight, train the 10-class profile. Never move photographs between splits.

## Train later (regular PowerShell)

Stop collector (Ctrl+C). Use new output name, preserving the six-class model.

    cd D:\Dev\electronics_tinyml\EdgeInventory_14
    $tfpy = "D:\Dev\electronics_tinyml\.venv\Scripts\python.exe"
    & $tfpy .\train_v3.py --data "$HOME\Downloads\tinyML_Data" --profile demo --min-train 20 --min-val 5 --min-test 5 --audit
    & $tfpy .\train_v3.py --data "$HOME\Downloads\tinyML_Data" --profile demo --min-train 20 --min-val 5 --min-test 5 --epochs 250 --out .\artifacts_14

Profile demo = 14 classes. Profile fallback = 10 classes. If choosing fallback use --profile fallback in both commands and output artifacts_10. Test selection defaults to test_b only. Keep this session fresh and do not use its results to choose training hyperparameters; use validation. If actual sample counts are lower, audit reports missing images, and thresholds can be deliberately reduced (report actual counts).

## Deploy later (ESP-IDF PowerShell, only when model is ready)

    cd D:\Dev\electronics_tinyml\EdgeInventory_14
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install_model.ps1 -Artifacts "D:\Dev\electronics_tinyml\EdgeInventory_14\artifacts_14"
    cd D:\Dev\esp32_idf_tests\electronics_inventory
    ninja -C build -j 1

Only after successful build:
    idf.py -p COM3 flash

Then re-open the updated collector using the first commands. Review device class count, golden log and actual live performance. Installer backs up old firmware main directory and replaces classifier + generated headers. If necessary restore those four files from the printed backup path, then rebuild and flash. Do not change YOLO code.

## Validation performed on package
Python syntax, JS syntax, 14- and 10-class profile membership, real prior 84-JPEG dataset counts, simulated USB capture with new class and fresh-test accounting, HTTP endpoints, archival and fresh-test audit. Actual Windows COM3/ESP32 and expanded model training/deployment are not executed in this workspace.
