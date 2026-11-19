# Upload with Ground Truth Mask - User Guide

## Overview
The web app now supports uploading **both an aerial image and an optional ground truth mask** for custom inference. This allows you to see GT vs Prediction comparison even for your own images.

## API Usage

### Endpoint
```
POST /api/predict_upload
```

### Parameters
- `file` (required): RGB aerial image (PNG/JPG)
- `mask_file` (optional): Ground truth mask in raw LoveDA format
- `bnd_thresh` (optional): Boundary detection threshold (default: 0.08)
- `bnd_style` (optional): Boundary edge style - "white", "amber", or "cyan" (default: "white")

### Mask Format
The mask file should be in **raw LoveDA format**:
- Pixel value 0: No-data (ignore)
- Pixel value 1: Background
- Pixel value 2: Building
- Pixel value 3: Road
- Pixel value 4: Water
- Pixel value 5: Barren
- Pixel value 6: Forest
- Pixel value 7: Agricultural

The web app will automatically:
1. Convert raw values to display categories (merging background + agricultural as lime)
2. Colorize using the target palette (lime/red/yellow/cyan/purple/dark green)
3. Compute GT percentages for comparison with predictions

## Example: Python Requests

### Upload with mask
```python
import requests

with open('my_image.png', 'rb') as img, open('my_mask.png', 'rb') as mask:
    files = {
        'file': ('image.png', img, 'image/png'),
        'mask_file': ('mask.png', mask, 'image/png'),
    }
    response = requests.post(
        'http://localhost:8000/api/predict_upload?bnd_thresh=0.05',
        files=files
    )
    data = response.json()
    
    # data['gt_b64'] will contain the colorized ground truth
    # data['class_stats'] will show both pred_pct and gt_pct
```

### Upload without mask
```python
import requests

with open('my_image.png', 'rb') as img:
    files = {'file': ('image.png', img, 'image/png')}
    response = requests.post(
        'http://localhost:8000/api/predict_upload',
        files=files
    )
    data = response.json()
    
    # data['gt_b64'] will be None
    # data['class_stats'] will show pred_pct only
```

## Example: cURL

### Upload with mask
```bash
curl -X POST http://localhost:8000/api/predict_upload \
  -F "file=@my_image.png" \
  -F "mask_file=@my_mask.png" \
  -F "bnd_thresh=0.05"
```

### Upload without mask
```bash
curl -X POST http://localhost:8000/api/predict_upload \
  -F "file=@my_image.png"
```

## Frontend Integration (TODO)

To integrate this into the HTML frontend, you would need to:

1. Add a second file input for the optional mask:
```html
<input type="file" id="mask-upload" accept=".png,.jpg,.jpeg" />
```

2. Modify the upload handler to include both files:
```javascript
async function uploadFiles() {
    const formData = new FormData();
    formData.append('file', imageFile);
    
    // Optional mask
    const maskFile = document.getElementById('mask-upload').files[0];
    if (maskFile) {
        formData.append('mask_file', maskFile);
    }
    
    const response = await fetch('/api/predict_upload?bnd_thresh=0.05', {
        method: 'POST',
        body: formData
    });
    
    const data = await response.json();
    
    // data.gt_b64 will be present if mask was uploaded
    // Update panel (b) with GT visualization
}
```

3. Update the UI to show/hide GT panel based on whether `data.gt_b64` is present

## Response Format

```json
{
  "dataset": "loveda",
  "dataset_name": "LoveDA Aerial (6 Classes)",
  "resolution": "1024×1024 px",
  "latency_ms": 450.2,
  "orig_b64": "data:image/png;base64,...",
  "gt_b64": "data:image/png;base64,..." or null,
  "mask_b64": "data:image/png;base64,...",
  "bnd_b64": "data:image/png;base64,...",
  "overlay_b64": "data:image/png;base64,...",
  "filename": "my_image.png",
  "mask_filename": "my_mask.png" (if provided),
  "class_stats": [
    {
      "name": "Agricultural / Field",
      "pred_pct": 71.58,
      "gt_pct": 84.83 (or null if no mask),
      "hex": "#84cc16"
    },
    ...
  ]
}
```

## Benefits

✅ Compare your model predictions against your own ground truth labels  
✅ See GT vs Pred percentages side-by-side  
✅ Visualize both masks with the same color palette  
✅ Works with any LoveDA-format aerial image  
✅ Optional - works without mask just like before  

## Notes

- Mask is optional - if not provided, behavior is same as before (no GT panel)
- Mask file is temporarily saved during inference and deleted after
- Mask values are automatically converted from raw (1-7) to display categories (0-5)
- Background (raw 1) and Agricultural (raw 7) are merged into single lime category
- Image and mask are resized to 1024×1024 for inference
