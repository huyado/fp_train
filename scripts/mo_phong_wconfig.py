import os
import time
import argparse
import importlib
from datetime import datetime
from collections import deque, Counter
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import tensorflow as tf
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

def load_config(config_path):
    config_module = importlib.import_module(config_path)
    return config_module.CONFIG

def get_expected_input_dim(feature_type):
    if feature_type == 'pose_only':
        return 99
    if feature_type == 'pose_velocity':
        return 198
    if feature_type == 'pose_velocity_acceleration':
        return 297
    raise ValueError(f'feature_type không hợp lệ: {feature_type}')

def normalize_pose(pose_xyz, scale_type='shoulder'):
    left_hip = pose_xyz[23]
    right_hip = pose_xyz[24]
    hip_center = (left_hip + right_hip) / 2.0
    pose_xyz = pose_xyz - hip_center
    if scale_type == 'shoulder':
        left_point = pose_xyz[11]
        right_point = pose_xyz[12]
    elif scale_type == 'hip':
        left_point = pose_xyz[23]
        right_point = pose_xyz[24]
    else:
        raise ValueError(f'scale_type không hợp lệ: {scale_type}')
    scale_dist = np.linalg.norm(left_point - right_point)
    if scale_dist > 1e-06:
        pose_xyz = pose_xyz / scale_dist
    return pose_xyz

def build_feature(pose_xyz, velocity, acceleration, feature_type):
    if feature_type == 'pose_only':
        feature = pose_xyz.flatten()
    elif feature_type == 'pose_velocity':
        feature = np.concatenate([pose_xyz.flatten(), velocity.flatten()])
    elif feature_type == 'pose_velocity_acceleration':
        feature = np.concatenate([pose_xyz.flatten(), velocity.flatten(), acceleration.flatten()])
    else:
        raise ValueError(f'feature_type không hợp lệ: {feature_type}')
    return feature.astype(np.float32)

def extract_features(landmarks, prev_pose, prev_velocity, config):
    pose_xyz = []
    for lm in landmarks:
        pose_xyz.append([lm.x, lm.y, lm.z])
    pose_xyz = np.array(pose_xyz, dtype=np.float32).reshape(33, 3)
    if config['use_normalization']:
        pose_xyz = normalize_pose(pose_xyz, scale_type=config['scale_type'])
    if prev_pose is None:
        velocity = np.zeros_like(pose_xyz, dtype=np.float32)
        acceleration = np.zeros_like(pose_xyz, dtype=np.float32)
    else:
        velocity = pose_xyz - prev_pose
        if prev_velocity is None:
            acceleration = np.zeros_like(pose_xyz, dtype=np.float32)
        else:
            acceleration = velocity - prev_velocity
    feature = build_feature(pose_xyz=pose_xyz, velocity=velocity, acceleration=acceleration, feature_type=config['feature_type'])
    return (feature, pose_xyz.copy(), velocity.copy())

class FallAlertState:

    def __init__(self, config):
        self.fps = config['fps']
        self.lying_id = config['lying_id']
        self.fall_id = config['fall_id']
        self.recovery_labels = set(config['recovery_labels'])
        self.fall_check_window_frames = int(config['fall_check_seconds'] * self.fps)
        self.lying_alert_frames = int(config['lying_alert_seconds'] * self.fps)
        self.fall_candidate = False
        self.fall_start_frame = None
        self.lying_count_after_fall = 0
        self.fall_alert = False

    def reset(self):
        self.fall_candidate = False
        self.fall_start_frame = None
        self.lying_count_after_fall = 0
        self.fall_alert = False

    def update(self, pred_class, frame_idx):
        if self.fall_alert:
            if pred_class in self.recovery_labels:
                self.reset()
            return self.fall_alert
        if pred_class == self.fall_id:
            self.fall_candidate = True
            self.fall_start_frame = frame_idx
            self.lying_count_after_fall = 0
        if self.fall_candidate:
            if self.fall_start_frame is not None:
                if frame_idx - self.fall_start_frame > self.fall_check_window_frames:
                    self.reset()
                    return self.fall_alert
            if pred_class == self.lying_id:
                self.lying_count_after_fall += 1
                if self.lying_count_after_fall >= self.lying_alert_frames:
                    self.fall_alert = True
            elif pred_class in self.recovery_labels:
                self.reset()
        return self.fall_alert

def play_fall_beep(config, last_beep_time):
    if not config.get("enable_beep", True):
        return last_beep_time

    current_time = time.time()

    if current_time - last_beep_time < config["beep_interval"]:
        return last_beep_time

    sound_path = config.get("alert_sound_path")

    try:
        if HAS_WINSOUND and sound_path and os.path.exists(sound_path):
            winsound.PlaySound(
                sound_path,
                winsound.SND_FILENAME | winsound.SND_ASYNC
            )
        elif HAS_WINSOUND:
            winsound.Beep(
                int(config["beep_frequency"]),
                int(config["beep_duration_ms"])
            )

    except Exception:
        pass

    return current_time

def majority_vote_smoothing(y_pred, video_ids, window=15):
    y_smooth = y_pred.copy()
    half = window // 2
    for video in np.unique(video_ids):
        idxs = np.where(video_ids == video)[0]
        preds_video = y_pred[idxs]
        smooth_video = []
        for i in range(len(preds_video)):
            start = max(0, i - half)
            end = min(len(preds_video), i + half + 1)
            labels_window = preds_video[start:end]
            majority_label = Counter(labels_window).most_common(1)[0][0]
            smooth_video.append(majority_label)
        y_smooth[idxs] = smooth_video
    return y_smooth

def frames_to_segments(frame_df, label_col, label_map, ignore_label=None):
    segments = []
    for video, df_vid in frame_df.groupby('video'):
        df_vid = df_vid.sort_values('frame').reset_index(drop=True)
        current_label = None
        start_frame = None
        prev_frame = None
        for _, row in df_vid.iterrows():
            label = int(row[label_col])
            frame = int(row['frame'])
            if ignore_label is not None and label == ignore_label:
                if current_label is not None:
                    segments.append({'video': video, 'ID': current_label, 'start': start_frame, 'stop': prev_frame, 'label': label_map[current_label]})
                    current_label = None
                    start_frame = None
                prev_frame = frame
                continue
            if current_label is None:
                current_label = label
                start_frame = frame
            elif label != current_label or frame != prev_frame + 1:
                segments.append({'video': video, 'ID': current_label, 'start': start_frame, 'stop': prev_frame, 'label': label_map[current_label]})
                current_label = label
                start_frame = frame
            prev_frame = frame
        if current_label is not None:
            segments.append({'video': video, 'ID': current_label, 'start': start_frame, 'stop': prev_frame, 'label': label_map[current_label]})
    return pd.DataFrame(segments)

def remove_short_segments(segments_df, label_map, min_len=15):
    cleaned_all = []
    if segments_df.empty:
        return segments_df.copy()
    for video, df_vid in segments_df.groupby('video'):
        segs = df_vid.sort_values('start').to_dict('records')
        changed = True
        while changed:
            changed = False
            new_segs = []
            i = 0
            while i < len(segs):
                seg = segs[i]
                length = int(seg['stop']) - int(seg['start']) + 1
                if length < min_len and len(segs) > 1:
                    changed = True
                    if i > 0 and i < len(segs) - 1:
                        prev_seg = new_segs[-1]
                        next_seg = segs[i + 1]
                        prev_len = int(prev_seg['stop']) - int(prev_seg['start']) + 1
                        next_len = int(next_seg['stop']) - int(next_seg['start']) + 1
                        if prev_len >= next_len:
                            prev_seg['stop'] = seg['stop']
                            i += 1
                        else:
                            next_seg['start'] = seg['start']
                            i += 1
                    elif i == 0:
                        next_seg = segs[i + 1]
                        next_seg['start'] = seg['start']
                        i += 1
                    else:
                        prev_seg = new_segs[-1]
                        prev_seg['stop'] = seg['stop']
                        i += 1
                else:
                    new_segs.append(seg)
                    i += 1
            segs = new_segs
        for seg in segs:
            seg['label'] = label_map[int(seg['ID'])]
        cleaned_all.extend(segs)
    cleaned_df = pd.DataFrame(cleaned_all)
    if cleaned_df.empty:
        return cleaned_df
    cleaned_df = cleaned_df.sort_values(['video', 'start']).reset_index(drop=True)
    return cleaned_df

def post_process_predictions(frame_predictions, output_paths, config):
    if len(frame_predictions) == 0:
        print('\nKhông có prediction nào được lưu.')
        return
    label_map = config['label_map']
    pred_df = pd.DataFrame(frame_predictions)
    pred_df['y_pred_smooth'] = majority_vote_smoothing(pred_df['y_pred_raw'].values, pred_df['video'].values, window=config['smoothing_window'])
    pred_df['label_raw'] = pred_df['y_pred_raw'].map(label_map)
    pred_df['label_realtime'] = pred_df['y_pred_realtime'].map(label_map)
    pred_df['label_smooth'] = pred_df['y_pred_smooth'].map(label_map)
    segments_df = frames_to_segments(pred_df, label_col='y_pred_smooth', label_map=label_map)
    cleaned_segments_df = remove_short_segments(segments_df, label_map=label_map, min_len=config['min_segment_len'])
    pred_df.to_csv(output_paths['frame_prediction_path'], index=False)
    segments_df.to_csv(output_paths['segment_path'], index=False)
    cleaned_segments_df.to_csv(output_paths['cleaned_segment_path'], index=False)
    print('\nĐã lưu frame prediction tại:')
    print(output_paths['frame_prediction_path'])
    print('\nĐã lưu segment prediction tại:')
    print(output_paths['segment_path'])
    print('\nĐã lưu cleaned segment prediction tại:')
    print(output_paths['cleaned_segment_path'])
    print('\nRAW SEGMENTS')
    print(segments_df)
    print('\nCLEANED SEGMENTS')
    print(cleaned_segments_df)

def open_camera(config):
    backend = cv2.CAP_DSHOW if config.get('use_dshow', True) else 0
    for camera_index in config['camera_indices']:
        print(f'Đang mở camera {camera_index}...')
        if backend == 0:
            cap = cv2.VideoCapture(camera_index)
        else:
            cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            print(f'Đã mở camera {camera_index} thành công.')
            return (cap, camera_index)
        cap.release()
    raise RuntimeError('Không mở được camera. Kiểm tra lại webcam hoặc camera_indices trong config.')

def prepare_output(config, width, height):
    run_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_output_dir = os.path.join(config['base_output_dir'], f'realtime_{run_time}')
    os.makedirs(run_output_dir, exist_ok=True)
    output_paths = {'run_output_dir': run_output_dir, 'video_path': os.path.join(run_output_dir, config['output_video_name']), 'frame_prediction_path': os.path.join(run_output_dir, config['frame_prediction_name']), 'segment_path': os.path.join(run_output_dir, config['segment_name']), 'cleaned_segment_path': os.path.join(run_output_dir, config['cleaned_segment_name'])}
    video_writer = None
    if config.get('save_video', True):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_paths['video_path'], fourcc, config['fps'], (width, height))
        if not video_writer.isOpened():
            raise RuntimeError(f"Không mở được VideoWriter. Kiểm tra lại output path: {output_paths['video_path']}")
    print('\nOutput folder:')
    print(output_paths['run_output_dir'])
    if config.get('save_video', True):
        print('\nVideo output:')
        print(output_paths['video_path'])
    return (video_writer, output_paths)

def draw_action_text(frame, action_text, text_color, pose_landmarks):
    nose = pose_landmarks.landmark[0]
    h, w, _ = frame.shape
    head_x = int(nose.x * w)
    y = int(nose.y * h) - 90
    if y < 30:
        y = 30
    (text_w, _), _ = cv2.getTextSize(action_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
    x = head_x - text_w // 2
    if x < 10:
        x = 10
    if x + text_w > w:
        x = w - text_w - 10
    cv2.putText(frame, action_text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs.realtime_config', help='Ví dụ: configs.realtime_config')
    args = parser.parse_args()
    config = load_config(args.config)
    expected_dim = get_expected_input_dim(config['feature_type'])
    if config['input_dim'] != expected_dim:
        raise ValueError(f"Config sai input_dim. feature_type={config['feature_type']} cần {expected_dim}, nhưng config đang là {config['input_dim']}")
    print('\nĐang load model...')
    print('Model path:', config['model_path'])
    model = tf.keras.models.load_model(config['model_path'])
    print('Load model xong.')
    print('Model input shape:', model.input_shape)
    model_window_size = model.input_shape[1]
    model_feature_size = model.input_shape[-1]
    if model_window_size != config['window_size']:
        raise ValueError(f"Model window_size = {model_window_size}, nhưng config window_size = {config['window_size']}")
    if model_feature_size != config['input_dim']:
        raise ValueError(f"Model input_dim = {model_feature_size}, nhưng config input_dim = {config['input_dim']}")
    cap, used_camera_index = open_camera(config)
    cap.set(cv2.CAP_PROP_FPS, config['fps'])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config['frame_width'])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config['frame_height'])
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width == 0 or height == 0:
        width = config['frame_width']
        height = config['frame_height']
    print('Camera index:', used_camera_index)
    print('Camera width:', width)
    print('Camera height:', height)
    video_writer, output_paths = prepare_output(config=config, width=width, height=height)
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    pose = mp_pose.Pose(static_image_mode=config['mediapipe_static_image_mode'], model_complexity=config['mediapipe_model_complexity'], smooth_landmarks=config['mediapipe_smooth_landmarks'], min_detection_confidence=config['mediapipe_min_detection_confidence'], min_tracking_confidence=config['mediapipe_min_tracking_confidence'])
    window_size = config['window_size']
    input_dim = config['input_dim']
    predict_every = config['predict_every']
    label_map = config['label_map']
    sequence_buffer = deque(maxlen=window_size)
    frame_idx = 0
    last_pred_class = None
    last_confidence = 0.0
    prev_pose = None
    prev_velocity = None
    frame_predictions = []
    fall_state = FallAlertState(config)
    last_beep_time = 0.0

    if config.get('show_window', True):
        cv2.namedWindow('HAR Realtime', cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            'HAR Realtime',
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN
        )
    print('\nPress Q to quit')
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Không đọc được frame từ camera.')
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            action_text = 'DANG NHAN DANG...'
            text_color = (0, 255, 0)
            if results.pose_landmarks:
                mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                landmarks = results.pose_landmarks.landmark
                feature, prev_pose, prev_velocity = extract_features(landmarks=landmarks, prev_pose=prev_pose, prev_velocity=prev_velocity, config=config)
                if feature.shape[0] != input_dim:
                    raise ValueError(f'Sai số feature realtime. Đang là {feature.shape[0]}, nhưng config/model cần {input_dim}.')
                sequence_buffer.append(feature)
                if len(sequence_buffer) == window_size:
                    if frame_idx % predict_every == 0:
                        input_data = np.array(sequence_buffer, dtype=np.float32)
                        input_data = np.expand_dims(input_data, axis=0)
                        pred = model.predict(input_data, verbose=0)[0]
                        last_pred_class = int(np.argmax(pred))
                        last_confidence = float(np.max(pred))
                    if last_pred_class is not None:
                        current_alert = fall_state.update(last_pred_class, frame_idx)
                        if current_alert:
                            action_text = 'CANH BAO NGA!'
                            text_color = (0, 0, 255)
                            last_beep_time = play_fall_beep(config=config, last_beep_time=last_beep_time)
                        else:
                            action_text = f'{label_map[last_pred_class]} ({last_confidence:.2f})'
                            if fall_state.fall_candidate:
                                text_color = (0, 165, 255)
                            elif last_pred_class == config['fall_id']:
                                text_color = (0, 0, 255)
                            else:
                                text_color = (0, 255, 0)
                        frame_predictions.append({'video': config['video_name'], 'frame': frame_idx, 'y_pred_raw': last_pred_class, 'y_pred_realtime': last_pred_class, 'confidence': last_confidence, 'fall_candidate': fall_state.fall_candidate, 'lying_count_after_fall': fall_state.lying_count_after_fall, 'fall_alert': fall_state.fall_alert})
                draw_action_text(frame=frame, action_text=action_text, text_color=text_color, pose_landmarks=results.pose_landmarks)
            else:
                prev_pose = None
                prev_velocity = None
                sequence_buffer.clear()
                last_pred_class = None
                last_confidence = 0.0
                fall_state.reset()
                cv2.putText(frame, 'No pose detected', (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            if video_writer is not None:
                video_writer.write(frame)
            # if config.get('show_window', True):
            #     cv2.imshow('HAR Realtime', frame)
            #     if cv2.waitKey(1) & 255 == ord('q'):
            #         break
            if config.get('show_window', True):
                display_frame = frame

                if config.get("resize_display", False):
                    display_frame = cv2.resize(
                        frame,
                        (config["display_width"], config["display_height"])
                    )

                cv2.imshow('HAR Realtime', display_frame)

                if cv2.waitKey(1) & 255 == ord('q'):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        pose.close()
        post_process_predictions(frame_predictions=frame_predictions, output_paths=output_paths, config=config)
        if config.get('save_video', True):
            print('\nĐã lưu video tại:')
            print(output_paths['video_path'])
        print('\nTất cả output nằm trong folder:')
        print(output_paths['run_output_dir'])
if __name__ == '__main__':
    main()
