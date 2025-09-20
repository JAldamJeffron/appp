import os, uuid, json, math, time
from datetime import datetime
from flask import Flask, request, render_template_string, jsonify
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from scipy.stats import zscore

# ----------------- Config / thresholds -----------------
MP_POSE_CONF = dict(static_image_mode=False, model_complexity=1,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
OPTICAL_FLOW_FREEZE_THRESH = 0.5    # mean optical flow below = possible freeze
JUMP_DISP_THRESH = 3000.0           # very large displacement => jump cut
Z_SCORE_ALERT = 3.0
ISOF_CONTAMINATION = 0.05
SPIKE_MULTIPLIER = 2.5

BENCHMARKS = {
    'pushup': {'18-29': {'male': {'normal_mean':25,'athlete_mean':60,'std':10},
                         'female': {'normal_mean':15,'athlete_mean':45,'std':8}}},
    'squat': {'18-29': {'male': {'normal_mean':40,'athlete_mean':100,'std':12},
                        'female': {'normal_mean':40,'athlete_mean':100,'std':12}}},
    'crunch': {'18-29': {'male': {'normal_mean':30,'athlete_mean':70,'std':10},
                         'female': {'normal_mean':30,'athlete_mean':70,'std':10}}}
}

UPLOAD_DIR = "uploads"
REPORT_DIR = "reports"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

# ----------------- utilities -----------------
def angle_between(a,b,c):
    a=np.array(a); b=np.array(b); c=np.array(c)
    ba=a-b; bc=c-b
    denom=(np.linalg.norm(ba)*np.linalg.norm(bc)+1e-8)
    cosang = np.dot(ba,bc)/denom
    cosang = np.clip(cosang,-1.0,1.0)
    return float(math.degrees(math.acos(cosang)))

def lm_xy(lm, idx, w, h):
    return (lm[idx].x*w, lm[idx].y*h)

# ----------------- feature extraction -----------------
def extract_features(video_path, max_frames=None, show_progress=False):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    features = {'times':[], 'flow_mag':[], 'disp_mean':[], 'joint_angles':[]}
    JOINT_DEFS = {
        'left_elbow': (11,13,15),
        'right_elbow': (12,14,16),
        'left_knee': (23,25,27),
        'right_knee': (24,26,28),
        'shoulder_torso': (11,23,25)
    }
    prev_gray = None
    prev_landmarks = None
    t = 0.0
    frame_idx = 0
    with mp_pose.Pose(**MP_POSE_CONF) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            if max_frames and frame_idx >= max_frames: break
            h,w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            flow_mean = 0.0
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                                    pyr_scale=0.5, levels=3, winsize=15,
                                                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
                mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
                flow_mean = float(np.mean(mag))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            disp = 0.0
            joint_map = {}
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                # angles
                for name, (ia,ib,ic) in JOINT_DEFS.items():
                    try:
                        a = lm_xy(lm, ia, w, h); b = lm_xy(lm, ib, w, h); c = lm_xy(lm, ic, w, h)
                        joint_map[name] = angle_between(a,b,c)
                    except Exception:
                        joint_map[name] = float('nan')
                # displacement mean
                if prev_landmarks is not None:
                    s=0.0; cnt=0
                    for i in range(len(lm)):
                        try:
                            x1,y1 = lm[i].x*w, lm[i].y*h
                            x0,y0 = prev_landmarks[i].x*w, prev_landmarks[i].y*h
                            s += math.hypot(x1-x0, y1-y0); cnt += 1
                        except Exception:
                            pass
                    disp = s / (cnt+1e-8)
            else:
                joint_map = {k: float('nan') for k in JOINT_DEFS.keys()}

            features['times'].append(t)
            features['flow_mag'].append(flow_mean)
            features['disp_mean'].append(disp)
            features['joint_angles'].append(joint_map)

            prev_gray = gray
            prev_landmarks = res.pose_landmarks.landmark if res.pose_landmarks else None
            t += 1.0/fps
            frame_idx += 1
            if show_progress and frame_idx % 200 == 0:
                print(f"Processed {frame_idx} frames...")
    cap.release()
    features['flow_mag'] = np.array(features['flow_mag'])
    features['disp_mean'] = np.array(features['disp_mean'])
    return features, fps

# ----------------- tamper detectors -----------------
def detect_tamper(features, fps):
    alerts=[]
    mean_flow = float(np.nanmean(features['flow_mag']))
    if mean_flow < OPTICAL_FLOW_FREEZE_THRESH:
        alerts.append(('frame_freeze','low_mean_optical_flow', mean_flow))
    disp = features['disp_mean']
    if len(disp)>=5:
        med = np.median(disp)
        big_idx = np.where(disp > med*10 + JUMP_DISP_THRESH)[0]
        if big_idx.size>0:
            alerts.append(('jump_cut','large_landmark_displacement', big_idx.tolist()))
    zero_runs = np.where(features['flow_mag']<1e-4)[0]
    if zero_runs.size > 50:
        alerts.append(('repeat_frames','long_zero_flow_sequence', int(zero_runs.size)))
    return alerts

# ----------------- summary features -----------------
def summarize(features, fps):
    # build angle dataframe
    if len(features['joint_angles'])==0:
        return {}
    joint_names = list(features['joint_angles'][0].keys())
    angle_ts = {j: [] for j in joint_names}
    for amap in features['joint_angles']:
        for j in joint_names:
            angle_ts[j].append(amap.get(j, np.nan))
    angle_df = pd.DataFrame(angle_ts)
    dt = 1.0/fps
    vel = angle_df.diff().fillna(0.0)/dt
    accel = vel.diff().fillna(0.0)/dt
    jerk = accel.diff().fillna(0.0)/dt
    summary = {'disp_mean': float(np.nanmean(features['disp_mean'])),
               'disp_std': float(np.nanstd(features['disp_mean']))}
    for j in joint_names:
        summary[f'{j}_angle_mean'] = float(np.nanmean(angle_df[j]))
        summary[f'{j}_vel_std'] = float(np.nanstd(vel[j]))
        summary[f'{j}_jerk_mean'] = float(np.nanmean(jerk[j]))
    return summary, angle_df, vel, accel, jerk

# ----------------- statistical anomaly -----------------
def detect_statistical(summary):
    # convert to vector
    keys = sorted(summary.keys())
    vec = np.array([summary[k] for k in keys], dtype=float)
    # synthetic normal data (POC)
    rng = np.random.RandomState(0)
    synthetic = np.vstack([vec + rng.normal(0, 0.1*np.where(vec!=0, np.abs(vec), 1.0)) for _ in range(200)])
    iso = IsolationForest(contamination=ISOF_CONTAMINATION, random_state=0)
    iso.fit(synthetic)
    score = float(iso.decision_function(vec.reshape(1,-1))[0])
    is_anom = iso.predict(vec.reshape(1,-1))[0]==-1
    zs = zscore(np.vstack([synthetic, vec]), axis=0)
    z_peak = float(np.nanmax(np.abs(zs[-1,:])))
    alerts=[]
    if is_anom or z_peak > Z_SCORE_ALERT:
        alerts.append(('statistical_anomaly','iso_score_zpeak', {'iso_score':score,'z_peak':z_peak}))
    return alerts, {'iso_score':score,'z_peak':z_peak}

# ----------------- rep estimation & spike detection -----------------
def estimate_reps(angle_df, exercise):
    if exercise=='pushup':
        key='right_elbow'
    elif exercise=='squat':
        key='right_knee'
    else:
        key='shoulder_torso'
    if key not in angle_df.columns:
        return 0
    ang = angle_df[key].interpolate().fillna(method='bfill').fillna(method='ffill')
    vel = ang.diff().fillna(0.0)
    peaks = ((vel.shift(1)>0) & (vel<0)).sum()
    return int(peaks)

def detect_spike(reps_count, exercise, age_range, gender):
    alerts=[]
    bench = BENCHMARKS.get(exercise, {}).get(age_range, {}).get(gender)
    if not bench:
        return alerts
    normal = bench['normal_mean']; athlete = bench['athlete_mean']; std = bench['std'] or 1.0
    if reps_count > athlete * SPIKE_MULTIPLIER:
        alerts.append(('spike_extreme','reps_far_above_athlete', {'reps':reps_count, 'threshold': athlete*SPIKE_MULTIPLIER}))
    if (reps_count - normal) / (std + 1e-8) > Z_SCORE_ALERT:
        alerts.append(('spike_stat','zscore_vs_normal', {'reps':reps_count, 'z': (reps_count-normal)/std}))
    if athlete and reps_count > athlete and reps_count <= athlete*SPIKE_MULTIPLIER:
        alerts.append(('above_athlete','reps_above_athlete', {'reps':reps_count, 'athlete':athlete}))
    return alerts

# ----------------- final decision: REAL or FAKE -----------------
def decide_verdict(all_alerts):
    """
    Simple rule-based verdict:
      - If there are tamper alerts (frame_freeze, jump_cut, repeat_frames) => FAKE
      - If there are statistical anomalies or extreme spikes => FAKE
      - If only mild alerts (above_athlete) => WARN (but we'll mark FAKE if multiple)
      - Otherwise REAL
    Returns: verdict ('REAL'|'FAKE'), confidence (0-1), reasons list
    """
    reasons = []
    score = 0.0
    tamper_flags = [a for a in all_alerts if a[0] in ('frame_freeze','jump_cut','repeat_frames')]
    stat_flags = [a for a in all_alerts if a[0]=='statistical_anomaly']
    spike_extreme = [a for a in all_alerts if a[0]=='spike_extreme']
    above_athlete = [a for a in all_alerts if a[0]=='above_athlete']
    if tamper_flags:
        reasons.append('tampering detected: ' + ','.join([f[0] for f in tamper_flags]))
        score += 0.6 + 0.2*min(len(tamper_flags),2)
    if stat_flags:
        reasons.append('statistical anomaly vs benchmark')
        score += 0.25
    if spike_extreme:
        reasons.append('extreme performance spike detected')
        score += 0.4
    if above_athlete and not (tamper_flags or stat_flags or spike_extreme):
        reasons.append('performance above athlete mean (needs verification)')
        score += 0.25
    # clamp score
    confidence = max(0.0, min(1.0, score))
    if tamper_flags or stat_flags or spike_extreme:
        verdict='FAKE'
    elif above_athlete:
        verdict='SUSPECT'  # not fully fake, but requires verification
    else:
        verdict='REAL'
    return verdict, confidence, reasons

# ----------------- pipeline wrapper -----------------
def analyze_file(path, exercise='pushup', age_range='18-29', gender='male', max_frames=None, show_progress=False):
    t0 = time.time()
    features, fps = extract_features(path, max_frames=max_frames, show_progress=show_progress)
    tamper = detect_tamper(features, fps)
    summary_info = {}
    summary, angle_df, vel, accel, jerk = summarize(features, fps)
    if summary:
        stat_alerts, stat_meta = detect_statistical(summary)
    else:
        stat_alerts, stat_meta = [], {}
    reps = 0
    if summary:
        reps = estimate_reps(angle_df, exercise)
        spike_alerts = detect_spike(reps, exercise, age_range, gender)
    else:
        spike_alerts = []
    all_alerts = tamper + stat_alerts + spike_alerts
    verdict, confidence, reasons = decide_verdict(all_alerts)
    report = {
        'video': path,
        'fps': fps,
        'frames': len(features['times']),
        'exercise': exercise,
        'age_range': age_range,
        'gender': gender,
        'reps_estimate': reps,
        'tamper_alerts': tamper,
        'stat_alerts': stat_alerts,
        'spike_alerts': spike_alerts,
        'all_alerts': all_alerts,
        'verdict': verdict,
        'confidence': confidence,
        'reasons': reasons,
        'summary': summary,
        'stat_meta': stat_meta,
        'elapsed_sec': time.time() - t0
    }
    return report

# ----------------- Flask UI -----------------
app = Flask(__name__)

UPLOAD_PAGE = """
<!doctype html>
<title>Upload sports video for REAL/FAKE analysis</title>
<h2>Upload video (mp4/mov/avi)</h2>
<form method=post enctype=multipart/form-data>
  <label>Video file: <input type=file name=video required></label><br><br>
  <label>Exercise:
    <select name=exercise>
      <option value="pushup">Pushup</option>
      <option value="squat">Squat</option>
      <option value="crunch">Crunch</option>
    </select>
  </label><br><br>
  <label>Age range:
    <select name=age_range>
      <option value="18-29">18-29</option>
      <option value="30-39">30-39</option>
    </select>
  </label><br><br>
  <label>Gender:
    <select name=gender><option value="male">Male</option><option value="female">Female</option></select>
  </label><br><br>
  <button type=submit>Upload & Analyze</button>
</form>
"""

RESULT_PAGE = """
<!doctype html>
<title>Analysis Result</title>
<h2>VERDICT: <strong>{{ verdict }}</strong> (confidence: {{ confidence }})</h2>
{% if reasons %}
  <h3>Reasons:</h3><ul>{% for r in reasons %}<li>{{ r }}</li>{% endfor %}</ul>
{% endif %}
<h3>Summary</h3>
<pre>{{ report | tojson(indent=2) }}</pre>
<a href="/">Analyze another video</a>
"""

@app.route("/", methods=["GET","POST"])
def upload_and_analyze():
    if request.method=="GET":
        return UPLOAD_PAGE
    f = request.files.get('video')
    if not f:
        return "No file provided", 400
    filename = f"{uuid.uuid4().hex}_{f.filename}"
    path = os.path.join(UPLOAD_DIR, filename)
    f.save(path)
    # params
    exercise = request.form.get('exercise','pushup')
    age_range = request.form.get('age_range','18-29')
    gender = request.form.get('gender','male')
    # run analysis (this can take time)
    report = analyze_file(path, exercise=exercise, age_range=age_range, gender=gender, show_progress=False)
    # save report
    report_name = filename + ".report.json"
    rp = os.path.join(REPORT_DIR, report_name)
    with open(rp, 'w') as jf:
        json.dump(report, jf, indent=2)
    verdict = report['verdict']
    confidence = report['confidence']
    reasons = report['reasons']
    return render_template_string(RESULT_PAGE, verdict=verdict, confidence=confidence, reasons=reasons, report=report)

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """
    API: POST multipart form with 'video' file + form fields exercise, age_range, gender
    Returns JSON report
    """
    f = request.files.get('video')
    if not f:
        return jsonify({'error':'no file'}), 400
    filename = f"{uuid.uuid4().hex}_{f.filename}"
    path = os.path.join(UPLOAD_DIR, filename)
    f.save(path)
    exercise = request.form.get('exercise','pushup')
    age_range = request.form.get('age_range','18-29')
    gender = request.form.get('gender','male')
    report = analyze_file(path, exercise=exercise, age_range=age_range, gender=gender, show_progress=False)
    return jsonify(report)

if __name__ == "__main__":
    print("Starting app (Python 3.10 recommended). Go to http://127.0.0.1:5000/")
    app.run(debug=True, threaded=True)

#hi
