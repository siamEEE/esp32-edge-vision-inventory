COLOR10 RESCUE — install into existing EdgeInventory_14 directory
No change to YOLO, collection interface, Wi-Fi, USB framing, or camera pins.
The input is 96x96x3 INT8, built from mean intensity, amplified chroma (2*(max-min), clipped) and green contrast (128+2G-R-B, clipped) of 5x5 blocks. It is not raw RGB. Red/blue order does not affect these features. JPEG decoder rounding may differ.
New classifier: Conv12/Conv24/Conv32, stride 2, AvgPool2, Dense32, training-only dropout, softmax. Uses 160 KiB arena reservation (not measured usage). Mild geometric, intensity and color feature augmentation on train only. Test_b was already evaluated, so its score is exploratory.
Steps:
1. Stop old dashboard. Optional: save a few wrong results before stopping, for compare_saved.py.
2. In PowerShell:
   cd D:\Dev\electronics_tinyml\EdgeInventory_14
   Expand-Archive -LiteralPath "$HOME\Downloads\EdgeInventory_Color10.zip" -DestinationPath .
   $tfpy = "D:\Dev\electronics_tinyml\.venv\Scripts\python.exe"
   & $tfpy .\train_color.py --data "$HOME\Downloads\tinyML_Data"
3. In ESP-IDF PowerShell:
   cd D:\Dev\electronics_tinyml\EdgeInventory_14
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install_color.ps1
   cd D:\Dev\esp32_idf_tests\electronics_inventory
   ninja -C build -j 1
   idf.py -p COM3 flash
4. In ordinary PowerShell:
   cd D:\Dev\electronics_tinyml\EdgeInventory_14
   $py = "D:\Dev\electronics_yolo\.venv\Scripts\python.exe"
   & $py .\esp32_cnn_color_dashboard.py --port COM3
5. Dashboard at http://127.0.0.1:8768/. Only device scores are displayed. Left=camera. Right=RGB crop preview (not literal three input planes). Save live results for independent checks.
6. Optional compare from training PowerShell:
   & $tfpy .\compare_saved.py
For old saved grayscale frames:
   & $tfpy .\compare_saved.py --artifacts .\artifacts_final10 --results "$HOME\Downloads\inspection_results"
Golden vector validates CNN numerical path, not the camera path or classification accuracy.
This package's Python syntax and preprocessing arithmetic were checked off-device. Model training, ESP-IDF build and hardware tests must run on the user's PC.
