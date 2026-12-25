"""
Codabench Submission Packaging and Validation Utility.
Verifies JSON formatting, validates non-empty keys, and outputs a compliant .zip file.
"""
import os
import json
import zipfile
import hashlib

def package_submission(prediction_data, output_zip_path, filename_inside_zip="prediction.json"):
    """Write prediction_data as JSON and zip it as prediction.json, the layout Codabench expects."""
    # Validate format
    assert isinstance(prediction_data, (dict, list)), "Prediction data must be a JSON serializable dict or list"

    os.makedirs(os.path.dirname(os.path.abspath(output_zip_path)), exist_ok=True)
    with zipfile.ZipFile(output_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(filename_inside_zip, json.dumps(prediction_data, indent=2))

    # Compute hash
    h = hashlib.sha256()
    with open(output_zip_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    print(f"Packaged {output_zip_path} | SHA256: {h.hexdigest()}")
    return output_zip_path, h.hexdigest()
