Copy the two Python files into D:\Dev\electronics_tinyml\EdgeInventory_14 (next to common.py and collect_usb.py).
Run train_rescue.py with --data "$HOME\Downloads\tinyML_Data" --out .\artifacts_rescue8 --epochs 160 --min-train 20 --min-val 5 --min-test 5.
Reuses original images and original splits; five circuit categories become POPULATED_BREADBOARD. No file moves or new captures. Loose resistor and capacitor excluded. Not electrical fault testing. Test_b has previously been examined, so results are exploratory.
Deploy using the existing install_model.ps1 pointing to artifacts_rescue8; rebuild and flash as previously done.
Run esp32_cnn_rescue_dashboard.py --port COM3 --artifacts .\artifacts_rescue8. The dashboard reads label names and count from the artifact and validates the incoming model protocol.
Train and validate on the actual laptop; host-tested dataset grouping, serial parsing and JS syntax only.
