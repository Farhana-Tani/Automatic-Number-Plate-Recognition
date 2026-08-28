from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def draw_border(img, top_left, bottom_right, color=(0, 255, 0), thickness=10, line_length_x=200, line_length_y=200):
    x1, y1 = top_left
    x2, y2 = bottom_right

    cv2.line(img, (x1, y1), (x1, y1 + line_length_y), color, thickness)  #-- top-left
    cv2.line(img, (x1, y1), (x1 + line_length_x, y1), color, thickness)

    cv2.line(img, (x1, y2), (x1, y2 - line_length_y), color, thickness)  #-- bottom-left
    cv2.line(img, (x1, y2), (x1 + line_length_x, y2), color, thickness)

    cv2.line(img, (x2, y1), (x2 - line_length_x, y1), color, thickness)  #-- top-right
    cv2.line(img, (x2, y1), (x2, y1 + line_length_y), color, thickness)

    cv2.line(img, (x2, y2), (x2, y2 - line_length_y), color, thickness)  #-- bottom-right
    cv2.line(img, (x2, y2), (x2 - line_length_x, y2), color, thickness)

    return img


def parse_bbox(value):
    """Parse the space-separated bbox format written by write_csv."""
    return [float(item) for item in value.strip('[]').split()]


def main():
    project_dir = Path(__file__).resolve().parent
    results_path = project_dir / 'test_interpolated.csv'
    video_path = project_dir / 'sample.mp4'
    if not results_path.exists():
        raise FileNotFoundError(
            f"Interpolated results not found: {results_path}. Run add_missing_data.py first."
        )
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    results = pd.read_csv(results_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open input video: {video_path}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(project_dir / 'out.mp4'), fourcc, fps, (width, height))

    license_plate = {}
    for car_id in np.unique(results['car_id']):
        car_results = results[results['car_id'] == car_id]
        best_row = car_results.loc[car_results['license_number_score'].idxmax()]
        license_plate[car_id] = {
            'license_crop': None,
            'license_plate_number': best_row['license_number'],
        }
        cap.set(cv2.CAP_PROP_POS_FRAMES, best_row['frame_nmr'])
        ret, frame = cap.read()
        if not ret:
            continue

        x1, y1, x2, y2 = parse_bbox(best_row['license_plate_bbox'])
        crop_width = max(1, int((x2 - x1) * 400 / max(1, y2 - y1)))
        license_crop = frame[int(y1):int(y2), int(x1):int(x2), :]
        if license_crop.size:
            license_plate[car_id]['license_crop'] = cv2.resize(license_crop, (crop_width, 400))

    frame_nmr = -1
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret = True
    while ret:
        ret, frame = cap.read()
        frame_nmr += 1
        if ret:
            df_ = results[results['frame_nmr'] == frame_nmr]
            for row_indx in range(len(df_)):
                car_x1, car_y1, car_x2, car_y2 = parse_bbox(df_.iloc[row_indx]['car_bbox'])
                draw_border(frame, (int(car_x1), int(car_y1)), (int(car_x2), int(car_y2)), (0, 255, 0), 25,
                            line_length_x=200, line_length_y=200)

                x1, y1, x2, y2 = parse_bbox(df_.iloc[row_indx]['license_plate_bbox'])
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 12)

                car_id = df_.iloc[row_indx]['car_id']
                license_crop = license_plate[car_id]['license_crop']
                if license_crop is None:
                    continue
                H, W, _ = license_crop.shape
                frame[int(car_y1) - H - 100:int(car_y1) - 100,
                      int((car_x2 + car_x1 - W) / 2):int((car_x2 + car_x1 + W) / 2), :] = license_crop
                cv2.putText(frame, str(license_plate[car_id]['license_plate_number']),
                            (int((car_x2 + car_x1 - W) / 2), int(car_y1 - H - 150)),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)

            out.write(frame)

    out.release()
    cap.release()


if __name__ == '__main__':
    main()