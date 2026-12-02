from pathlib import Path
from collections import defaultdict
import re
import SimpleITK as sitk

root = Path("../../3D/RICORD/dataset").resolve()

required = []

for split in ("train", "val", "test"):
    list_file = root / "lists" / f"RICORD_{split}.txt"
    for line in list_file.read_text().splitlines():
        if line.strip():
            required.append(line.split()[0])

series_index = defaultdict(list)

for group in ("1A", "1B"):
    dicom_root = root / f"RICORD_DICOM_{group}"

    for folder in dicom_root.rglob("*"):
        if not folder.is_dir():
            continue

        dicom_files = list(folder.glob("*.dcm"))
        if not dicom_files:
            continue

        patient_id = folder.parent.parent.name.replace(
            f"MIDRC-RICORD-{group}-", ""
        )

        if group == "1A":
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(dicom_files[0]))
            reader.ReadImageInformation()

            if not reader.HasMetaDataKey("0008|0020"):
                continue

            raw_date = reader.GetMetaData("0008|0020").strip()

            if not re.fullmatch(r"\d{8}", raw_date):
                continue

            date = (
                f"{raw_date[4:6]}-{raw_date[6:8]}-{raw_date[:4]}"
            )
            series_id = folder.name.rsplit(".", 1)[-1][-5:].lstrip(".")

        else:
            study_folder = folder.parent.name
            match = re.match(
                r"(\d{2}-\d{2}-\d{4})-", study_folder
            )
            if not match:
                continue

            date = match.group(1)
            series_id = folder.name.rsplit("-", 1)[-1].lstrip(".")

        key = (group, patient_id, date, series_id)
        series_index[key].append(folder)

# Preflight: validate every required mapping before conversion.
assigned = {}
mapping_errors = []

for filename in required:
    parts = Path(filename).parts
    group = parts[1].split("-")[-1]

    match = re.fullmatch(
        'ID(.+?)_date(\\d{2}-\\d{2}-\\d{4})_(.+)\\.nii\\.gz$',
        parts[-1]
    )

    if not match:
        mapping_errors.append(f"INVALID: {filename}")
        continue

    patient_id, date, series_name = match.groups()
    series_id = series_name.rsplit("-", 1)[-1].split(".")[-1]
    candidates = series_index.get(
        (group, patient_id, date, series_id), []
    )

    if len(candidates) != 1:
        mapping_errors.append(
            f"MATCH ERROR: {filename}: {len(candidates)} candidates"
        )
        continue

    folder = str(candidates[0].resolve())

    if folder in assigned:
        mapping_errors.append(
            f"DUPLICATE: {filename} and {assigned[folder]}"
        )
    else:
        assigned[folder] = filename

print("PREFLIGHT MAPPINGS:", len(assigned), flush=True)
print("PREFLIGHT ERRORS:", len(mapping_errors), flush=True)

if len(required) != 330 or mapping_errors:
    for error in mapping_errors:
        print(error, flush=True)
    raise SystemExit("Preflight failed; conversion not started.")

print("Required volumes:", len(required), flush=True)

converted = 0
skipped = 0
failed = 0
used_folders = {}

for filename in required:
    output = root / filename

    if output.exists():
        skipped += 1
        continue

    parts = Path(filename).parts
    group = parts[1].split("-")[-1]

    match = re.match(
        r"ID(.+?)_date(\d{2}-\d{2}-\d{4})_(.+)\.nii\.gz$",
        output.name
    )

    if not match:
        print("INVALID:", filename, flush=True)
        failed += 1
        continue

    patient_id, date, series_name = match.groups()
    series_id = series_name.rsplit("-", 1)[-1].split(".")[-1]

    key = (group, patient_id, date, series_id)
    candidates = series_index.get(key, [])

    if len(candidates) != 1:
        print("MATCH ERROR:", filename, len(candidates), flush=True)
        failed += 1
        continue

    folder = candidates[0]

    folder_key = str(folder.resolve())
    if folder_key in used_folders:
        print(
            "DUPLICATE SERIES:",
            filename,
            "already assigned to",
            used_folders[folder_key],
            flush=True
        )
        failed += 1
        continue

    used_folders[folder_key] = filename

    try:
        dicom_files = sorted(folder.glob("*.dcm"))
        if not dicom_files:
            raise RuntimeError("No DICOM files")

        metadata = sitk.ImageFileReader()
        metadata.SetFileName(str(dicom_files[0]))
        metadata.ReadImageInformation()

        modality = (
            metadata.GetMetaData("0008|0060").strip()
            if metadata.HasMetaDataKey("0008|0060") else ""
        )
        series_number = (
            metadata.GetMetaData("0020|0011").strip()
            if metadata.HasMetaDataKey("0020|0011") else ""
        )
        expected_number = series_name.split(".", 1)[0]

        if modality != "CT":
            raise RuntimeError(f"Unexpected modality: {modality}")

        try:
            numbers_match = int(series_number) == int(expected_number)
        except ValueError:
            numbers_match = False

        if not numbers_match:
            raise RuntimeError(
                f"Series number mismatch: {series_number} != {expected_number}"
            )

        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
            str(folder)
        )

        if len(files) < 10:
            raise RuntimeError(f"Too few slices: {len(files)}")

        if not files:
            raise RuntimeError("No readable DICOM files")

        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(files)
        image = reader.Execute()

        if image.GetDimension() != 3:
            raise RuntimeError("Not a 3D volume")

        output.parent.mkdir(parents=True, exist_ok=True)

        temporary = output.with_name(
            output.name.replace(".nii.gz", ".tmp.nii.gz")
        )

        sitk.WriteImage(image, str(temporary), True)
        temporary.replace(output)

        converted += 1
        print(
            f"CONVERTED {converted}: {filename}",
            flush=True
        )

    except Exception as exc:
        failed += 1
        temporary = output.with_name(
            output.name.replace(".nii.gz", ".tmp.nii.gz")
        )
        if temporary.exists():
            temporary.unlink()
        print("FAILED:", filename, exc, flush=True)

print("\nCONVERSION SUMMARY", flush=True)
print("Converted:", converted, flush=True)
print("Skipped existing:", skipped, flush=True)
print("Failed:", failed, flush=True)
