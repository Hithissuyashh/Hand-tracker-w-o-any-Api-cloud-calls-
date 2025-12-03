# camera_test.py
import cv2
import time
import numpy as np

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        return

    fps_interval = 1.0
    frame_count = 0
    last_time = time.time()

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        # ------------------------------------------------
        # HAND ROI (top-right region for better detection)
        # ------------------------------------------------
        roi_x1 = int(w * 0.45)
        roi_y1 = 0
        roi_x2 = w
        roi_y2 = int(h * 0.75)

        hand_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

        # ------------------------------------------------
        # STEP 1 — Adaptive Threshold ONLY on ROI
        # ------------------------------------------------
        gray = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (11, 11), 0)

        mask = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            6
        )

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        cv2.imshow("Hand Mask", mask)

        # ------------------------------------------------
        # STEP 2 — Find Contours in ROI
        # ------------------------------------------------
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hand_contour = None
        if len(cnts) > 0:
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
            hand_contour = cnts[0]

        fingertip = None

        # ------------------------------------------------
        # STEP 3 — Draw Contour + Fingertip (back to full frame)
        # ------------------------------------------------
        if hand_contour is not None and cv2.contourArea(hand_contour) > 4000:

            # Shift contour from ROI coords to main frame coords
            hand_contour_main = hand_contour + [roi_x1, roi_y1]

            cv2.drawContours(frame, [hand_contour_main], -1, (0, 255, 0), 2)

            hull = cv2.convexHull(hand_contour_main)
            cv2.drawContours(frame, [hull], -1, (255, 255, 0), 2)

            # Fingertip (highest point)
            topmost_index = hand_contour_main[:, :, 1].argmin()
            topmost = tuple(hand_contour_main[topmost_index][0])
            fingertip = topmost

            cv2.circle(frame, fingertip, 10, (0, 0, 255), -1)

        # ------------------------------------------------
        # VIRTUAL ZONE
        # ------------------------------------------------
        bx1, by1 = 200, 100
        bx2, by2 = 440, 380

        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
        cv2.putText(frame, "VIRTUAL ZONE", (bx1, by1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # ------------------------------------------------
        # SAFE / WARNING / DANGER LOGIC
        # ------------------------------------------------
        if fingertip is not None:
            fx, fy = fingertip

            # Distance to rectangle edges
            if bx1 < fx < bx2:
                dx = 0
            else:
                dx = min(abs(fx - bx1), abs(fx - bx2))

            if by1 < fy < by2:
                dy = 0
            else:
                dy = min(abs(fy - by1), abs(fy - by2))

            distance = min(dx, dy)

            # Draw guidance line
            cv2.line(frame, (fx, fy), (bx1, by1), (255, 255, 0), 2)

            # State Classification
            if distance > 70:
                state = "SAFE"
                color = (0, 255, 0)

            elif distance > 25:
                state = "WARNING"
                color = (0, 255, 255)

            else:
                state = "DANGER"
                color = (0, 0, 255)

                cv2.putText(frame, "DANGER  DANGER",
                            (150, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.4,
                            (0, 0, 255),
                            4)

            cv2.putText(frame, state,
                        (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        color,
                        3)

        # ------------------------------------------------
        # FPS
        # ------------------------------------------------
        frame_count += 1
        now = time.time()
        if now - last_time > fps_interval:
            fps = frame_count / (now - last_time)
            frame_count = 0
            last_time = now

            cv2.putText(frame, f"FPS: {fps:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2)

        # Display
        cv2.imshow("Camera test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
