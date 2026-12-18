import os

print("=" * 65)
print("WEEK 6 FINAL PROJECT FILE VALIDATION")
print("=" * 65)

folders = [
    "data/raw",
    "data/processed",
    "output",
    "output/charts",
    "output/reports"
]

for folder in folders:
    print("\nFOLDER:", folder)

    if not os.path.exists(folder):
        print("Folder not found!")
        continue

    files = sorted(os.listdir(folder))

    if not files:
        print("No files found.")
    else:
        for filename in files:
            filepath = os.path.join(folder, filename)

            if os.path.isfile(filepath):
                size_kb = os.path.getsize(filepath) / 1024
                print(f"{filename} ({size_kb:.2f} KB)")
            else:
                print(filename, "(folder)")

print("\n" + "=" * 65)
print("VALIDATION LIST COMPLETED")
print("=" * 65)
