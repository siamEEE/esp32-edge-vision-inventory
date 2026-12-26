# Publish the repository

The ZIP contains the complete working tree and both datasets. No external Git history or model binaries are included. These steps publish the files to GitHub using the account owner's authenticated GitHub CLI; use a new repository name if the intended one already exists.

Windows PowerShell, after installing Git and GitHub CLI:

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\ESP32_Edge_Vision_Inventory_GitHub.zip" -DestinationPath "D:\Dev"
cd D:\Dev\esp32-edge-vision-inventory
git init -b main
git add .
git commit -m "Initial release of ESP32 edge vision inventory project"
gh auth login
gh repo create siamEEE/esp32-edge-vision-inventory --public --source . --remote origin --push --description "ESP32-S3 TinyML and YOLO11n electronic component recognition and visual inspection over USB"
gh repo view --web
```

If `gh` is not installed, use `winget install --id GitHub.cli --exact` and reopen the terminal. Follow the browser authentication instructions. Confirm the intended account and the author's authorization to publish the original code and camera dataset under the specified licenses. This is public, so do not commit unredacted Wi-Fi credentials, student IDs, private papers or unpublished conference development. The original datasets are ordinary individual files, not giant archives; no Git LFS is needed for the packaged files.

After publishing, edit the repository About topics (suggested: esp32-s3, tinyml, tensorflow-lite-micro, yolov11, computer-vision, esp-idf, embedded-systems, object-detection). If the repository is under another owner or name, update the clone URLs in README, SETUP and CITATION.cff. Do not remove third-party attribution.
