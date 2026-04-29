import streamlit as st
import time
import random
import datetime
import logging
from pymongo import MongoClient
import plotly.graph_objects as go
from collections import defaultdict

# logging configuration
logging.basicConfig(
    filename='app.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s: %(message)s',
)
logger = logging.getLogger('cognicheck')

# Database setup
try:
    logger.info("Attempting MongoDB connection")
    client = MongoClient("mongodb+srv://admin:admin123@dementia.tu9mykv.mongodb.net/", serverSelectionTimeoutMS=2000)
    db = client["dementia"]
    session_collection = db["sessions"]
    # Check if connected
    client.server_info()
    db_connected = True
    logger.info("MongoDB connection successful")
except Exception as e:
    logger.error("MongoDB connection failed", exc_info=True)
    db_connected = False
    session_collection = None

def get_risk_level(score):
    if score >= 80: return 'Normal', 'bg-success'
    if score >= 60: return 'Mild Risk', 'bg-warning'
    if score >= 40: return 'Moderate Risk', 'bg-danger'
    return 'High Risk', 'bg-danger'

def build_timeline_chart(timeline: list, class_names: list):
    fig = go.Figure()
    colors = ["#a78bfa", "#60a5fa", "#34d399", "#f87171", "#fbbf24"]
    for i, cls in enumerate(class_names):
        y_vals = [t.get(cls, 0) for t in timeline]
        fig.add_trace(go.Scatter(
            x=[t["frame"] for t in timeline],
            y=y_vals,
            mode="lines",
            name=cls,
            line=dict(color=colors[i % len(colors)], width=2),
            fill="tozeroy",
            fillcolor=colors[i % len(colors)].replace(")", ",0.12)").replace("rgb", "rgba"),
        ))
    fig.update_layout(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font=dict(color="#c9d1d9", family="Inter"),
        xaxis=dict(title="Frame", gridcolor="#21262d"),
        yaxis=dict(title="Detection Count", gridcolor="#21262d"),
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
        margin=dict(l=20, r=20, t=20, b=20),
        height=300,
    )
    return fig

def show_metrics_compact(total_frames: int, detections_all: list):
    counts = defaultdict(int)
    for frame_dets in detections_all:
        for label, _ in frame_dets:
            counts[label] += 1

    total_dets = sum(counts.values())
    dominant = max(counts, key=counts.get) if counts else "—"
    frames_with_det = sum(1 for d in detections_all if d)

    cols = st.columns(2)
    cards = [
        ("Frames Evaluated", str(total_frames)),
        ("Frames w/ Detections", str(frames_with_det)),
        ("Total Detections", str(total_dets)),
        ("Dominant Class", dominant),
    ]
    for i, (label, val) in enumerate(cards):
        cols[i%2].markdown(
            f'<div style="background:#161b22;border:1px solid #30363d;border-radius:12px;padding:1rem;text-align:center;margin-bottom:10px;"><div style="font-size:1.5rem;font-weight:700;color:#a78bfa;">{val}</div>'
            f'<div style="font-size:0.8rem;color:#8b949e;margin-top:0.2rem;">{label}</div></div>',
            unsafe_allow_html=True,
        )

def render_cognicheck_tab():
   

    if 'cg_screen' not in st.session_state:
        st.session_state.cg_screen = 'start'
        st.session_state.cg_scores = {}
        st.session_state.cg_patient = ''

    # Define the 70/30 layout requested
    col_left, col_right = st.columns([7, 3], gap="large")

    with col_right:
        st.markdown("### 🧠 Live AI Monitor")
        
        
        # Native Streamlit layout placeholders
        st.markdown('<div style="background:#161b22; padding:15px; border-radius:12px; border: 1px solid #30363d; margin-top:10px;">', unsafe_allow_html=True)
        
        cam_placeholder = st.empty()
        labels_placeholder = st.empty()
        stats_placeholder = st.empty()
        
        # Default Offline State
        cam_placeholder.markdown("""
        <div style="width:100%; aspect-ratio:4/3; background:#0d1117; border-radius:8px; border:2px dashed #30363d; display:flex; align-items:center; justify-content:center; color:#8b949e; margin-bottom:10px;">
            Camera Offline
        </div>
        """, unsafe_allow_html=True)
        labels_placeholder.markdown('<div style="color:#8b949e;font-size:0.9rem;margin-bottom:15px;min-height:24px;">No detection</div>', unsafe_allow_html=True)
        stats_placeholder.markdown("""
        <div style="color:#c9d1d9; font-size:15px; background: #0d1117; padding: 10px; border-radius: 8px;">
            <div style="display:flex; justify-content:space-between; margin-bottom:5px;"><span>Dominant State:</span> <strong style="color:#a78bfa">None</strong></div>
            <div style="display:flex; justify-content:space-between;"><span>Current Hits:</span> <strong style="color:#60a5fa">0</strong></div>
        </div>
        """, unsafe_allow_html=True)
        
        # Controls
        st.markdown('<div style="margin-top: 15px; display: flex; gap: 10px;">', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if c1.button("▶ Start Camera", use_container_width=True, type="primary"):
            st.session_state.cg_cam_running = True
            st.session_state.cg_detections = []
            st.session_state.cg_timeline = []
            st.rerun()
        if c2.button("⏹ Stop Camera", use_container_width=True):
            st.session_state.cg_cam_running = False
            if 'cg_cap' in st.session_state and st.session_state.cg_cap is not None:
                st.session_state.cg_cap.release()
                st.session_state.cg_cap = None
            st.rerun()
        st.markdown('</div></div>', unsafe_allow_html=True)
        
        if 'cg_cam_running' not in st.session_state:
            st.session_state.cg_cam_running = False
            st.session_state.cg_detections = []
            st.session_state.cg_timeline = []

        # Analytics Rendering when stopped
        if not st.session_state.cg_cam_running and len(st.session_state.get('cg_detections', [])) > 0:
            st.markdown("### 📊 Session Analytics")
            show_metrics_compact(len(st.session_state.cg_timeline), st.session_state.cg_detections)
            
            # Detect unique classes found in timeline to pass to chart builder
            detected_classes = []
            for t in st.session_state.cg_timeline:
                for key, val in t.items():
                    if key != "frame" and val > 0 and key not in detected_classes:
                        detected_classes.append(key)
                        
            if detected_classes:
                st.plotly_chart(
                    build_timeline_chart(st.session_state.cg_timeline, detected_classes),
                    use_container_width=True,
                )


    with col_left:
        s = st.session_state.cg_screen
        
        # ── START SCREEN ──
        if s == 'start':
            st.markdown("<h1 style='text-align: center; color: #a78bfa; font-size: 3rem;'>🧠 CogniCheck</h1>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center; color: #8b949e; font-size: 1.2rem; margin-bottom: 2rem;'>A friendly cognitive screening test natively in Streamlit.</p>", unsafe_allow_html=True)
            
            pat = st.text_input("Your Name or Nickname:", placeholder="e.g. Maria")
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Begin Test 🚀", type="primary", use_container_width=True):
                if pat.strip():
                    st.session_state.cg_patient = pat.strip()
                    st.session_state.cg_screen = 'game_reaction'
                    st.rerun()
                else:
                    st.error("Please enter your name to continue.")

        # ── 1. REACTION GAME ──
        elif s == 'game_reaction':
            st.markdown("## ⚡ Reaction Time")
            st.write("When the big button turns **GREEN**, click 'CLICK NOW!' as fast as you can!")
            
            if 'react_phase' not in st.session_state:
                st.session_state.react_phase = 'intro'
                
            rp = st.session_state.react_phase
            
            if rp == 'intro':
                if st.button("Start Game 🎯", use_container_width=True):
                    st.session_state.react_phase = 'wait'
                    st.rerun()
            elif rp == 'wait':
                st.warning("Wait for it...", icon="⏳")
                time.sleep(random.uniform(1.5, 4.0))
                st.session_state.react_start = time.time()
                st.session_state.react_phase = 'click'
                st.rerun()
            elif rp == 'click':
                # Add a big green visual cue
                st.markdown("<div style='height: 200px; background-color: #34d399; border-radius: 20px; margin-bottom: 20px; display:flex; align-items:center; justify-content:center; text-align:center;'><h1 style='color: white; font-size: 4rem; margin:0;'>🟢</h1></div>", unsafe_allow_html=True)
                
                if st.button("🟢 CLICK NOW!", use_container_width=True, type="primary"):
                    rt = (time.time() - st.session_state.react_start) * 1000
                    score = max(0, min(100, 100 - (rt - 300) / 12))
                    st.session_state.cg_scores['reaction'] = round(score)
                    st.session_state.react_rt = rt
                    st.session_state.react_phase = 'done'
                    st.rerun()
            elif rp == 'done':
                rt = st.session_state.react_rt
                msg = "⚡ Great speed!" if rt < 500 else "👍 Good!" if rt < 900 else "🐢 A bit slow, keep trying!"
                st.success(f"{msg} ({rt:.0f}ms)")
                
                if st.button("Next Game ➜", use_container_width=True):
                    st.session_state.cg_screen = 'game_orientation'
                    st.rerun()

        # ── 2. ORIENTATION GAME ──
        elif s == 'game_orientation':
            st.markdown("## 🧭 Orientation Quiz")
            
            st.markdown("""
            <div style="background:#161b22; border:1px solid #30363d; border-radius:12px; padding:15px 20px; margin-bottom:20px;">
                <h3 style="color:#a78bfa; margin-top:0; font-size: 1.3rem;">🧠 Spatial & Temporal Assessment</h3>
                <p style="color:#8b949e; font-size:0.95rem; margin-bottom:0;">Please select the most accurate answers for your current situation.</p>
            </div>
            """, unsafe_allow_html=True)
            
            today = datetime.datetime.now().strftime("%A")
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            
            # Using horizontal layout for a more modern pill-like UI where possible
            q1 = st.radio("**1. What day is it today? 📅**", ["Select"] + days, index=0, horizontal=True)
            st.markdown("<hr style='border-top: 1px solid #30363d; margin: 15px 0;'>", unsafe_allow_html=True)
            
            q2 = st.radio("**2. Where are you right now? 🏠**", ["Select", "At home", "In a hospital", "At a clinic", "Outdoors"], index=0, horizontal=True)
            st.markdown("<hr style='border-top: 1px solid #30363d; margin: 15px 0;'>", unsafe_allow_html=True)
            
            q3 = st.radio("**3. Who accompanied you today? 👤**", ["Select", "Family member", "Friend", "Caregiver", "Came alone"], index=0, horizontal=True)
            st.markdown("<br>", unsafe_allow_html=True)
            
            if st.button("Submit Assessment ➜", type="primary", use_container_width=True):
                if q1 == "Select" or q2 == "Select" or q3 == "Select":
                    st.error("Please provide an answer to all three questions before continuing.")
                else:
                    score = 33 # base for answering
                    if q1 == today: score += 33
                    score += 34 # any answer to q2 and q3 is considered acceptable
                    st.session_state.cg_scores['orientation'] = min(100, score)
                    st.session_state.cg_screen = 'game_memory'
                    st.rerun()

        # ── 3. MEMORY GAME ──
        elif s == 'game_memory':
            st.markdown("## 🃏 Memory Match")
            st.write("Find the matching pairs!")
            
            if 'mem_cards' not in st.session_state:
                deck = ['🐱', '🌟', '🌳', '🐱', '🌟', '🌳']
                random.shuffle(deck)
                st.session_state.mem_cards = deck
                st.session_state.mem_flipped = []
                st.session_state.mem_matched = []
                st.session_state.mem_phase = 'show'
                st.session_state.mem_errors = 0
                st.session_state.mem_start = time.time()
                
            mp = st.session_state.mem_phase
            
            if mp == 'show':
                cols = st.columns(3)
                for i, emoji in enumerate(st.session_state.mem_cards):
                    cols[i%3].markdown(f"<div style='text-align:center; font-size:3rem; background:#161b22; padding:20px; border-radius:12px; margin-bottom:10px;'>{emoji}</div>", unsafe_allow_html=True)
                st.info("Memorize the cards! Hiding in 5 seconds...", icon="⏳")
                time.sleep(5)
                st.session_state.mem_phase = 'play'
                st.rerun()
                
            elif mp == 'play':
                cols = st.columns(3)
                for i, emoji in enumerate(st.session_state.mem_cards):
                    with cols[i%3]:
                        if i in st.session_state.mem_matched or i in st.session_state.mem_flipped:
                            # Show card face
                            st.markdown(f"<div style='text-align:center; font-size:3rem; background:#21262d; padding:20px; border-radius:12px; margin-bottom:10px;'>{emoji}</div>", unsafe_allow_html=True)
                        else:
                            # Show back of card button
                            if st.button("❓", key=f"mem_{i}", use_container_width=True):
                                if len(st.session_state.mem_flipped) < 2:
                                    st.session_state.mem_flipped.append(i)
                                    
                                    if len(st.session_state.mem_flipped) == 2:
                                        c1, c2 = st.session_state.mem_flipped
                                        if st.session_state.mem_cards[c1] == st.session_state.mem_cards[c2]:
                                            st.session_state.mem_matched.extend([c1, c2])
                                        else:
                                            st.session_state.mem_errors += 1
                                        st.rerun()
                                else:
                                    # Already 2 flipped and mismatched; clicking another card resets flipped
                                    st.session_state.mem_flipped = [i]
                                    st.rerun()
                
                if st.session_state.mem_errors > 0:
                    st.error(f"Wrong attempts: {st.session_state.mem_errors}")
                    
                if len(st.session_state.mem_matched) == 6:
                    ct = (time.time() - st.session_state.mem_start) * 1000
                    acc = max(0, min(80, 100 - (st.session_state.mem_errors * 15)))
                    speed_bonus = max(0, min(20, (30000 - ct) / 600))
                    st.session_state.cg_scores['memory'] = round(acc + speed_bonus)
                    st.success("All matched!")
                    if st.button("Next Game ➜", use_container_width=True):
                        st.session_state.cg_screen = 'game_sequence'
                        st.rerun()

        # ── 4. SEQUENCE GAME ──
        elif s == 'game_sequence':
            st.markdown("## 🎨 Sequence Repeat")
            st.write("Watch the pattern, then repeat it!")
            
            COLORS = {'🔴': 'Red', '🔵': 'Blue', '🟢': 'Green', '🟡': 'Yellow'}
            
            if 'seq_level' not in st.session_state:
                st.session_state.seq_level = 1
                st.session_state.seq_target = []
                st.session_state.seq_user = []
                st.session_state.seq_mistakes = 0
                st.session_state.seq_phase = 'intro'
                
            sp = st.session_state.seq_phase
            
            if sp == 'intro':
                if st.button("Start Game 🎯", use_container_width=True):
                    st.session_state.seq_phase = 'show'
                    st.session_state.seq_target.append(random.choice(list(COLORS.keys())))
                    st.rerun()
            elif sp == 'show':
                st.info("👀 Watch carefully...")
                ph = st.empty()
                for emoji in st.session_state.seq_target:
                    ph.markdown(f"<div style='text-align:center; font-size:6rem;'>{emoji}</div>", unsafe_allow_html=True)
                    time.sleep(0.8)
                    ph.empty()
                    time.sleep(0.3)
                st.session_state.seq_phase = 'input'
                st.rerun()
            elif sp == 'input':
                st.success("👆 Your turn! Repeat the sequence.")
                
                # Show entered sequence above the buttons
                input_progress = ''.join(st.session_state.seq_user) if st.session_state.seq_user else '...'
                st.markdown(f"<div style='text-align:center; font-size:4rem; letter-spacing:10px; min-height:80px; background:#161b22; border-radius:12px; margin-bottom:15px;'>{input_progress}</div>", unsafe_allow_html=True)
                
                cols = st.columns(4)
                for i, emoji in enumerate(COLORS.keys()):
                    if cols[i].button(emoji, key=f"seq_{i}", use_container_width=True):
                        st.session_state.seq_user.append(emoji)
                        idx = len(st.session_state.seq_user) - 1
                        
                        if st.session_state.seq_user[idx] != st.session_state.seq_target[idx]:
                            st.error("❌ Oops! Wrong.")
                            st.session_state.seq_mistakes += 1
                            st.session_state.seq_target = []
                            st.session_state.seq_user = []
                            
                            if st.session_state.seq_mistakes >= 3:
                                st.session_state.seq_phase = 'done'
                            else:
                                time.sleep(1)
                                st.session_state.seq_phase = 'show'
                                for _ in range(st.session_state.seq_level):
                                    st.session_state.seq_target.append(random.choice(list(COLORS.keys())))
                            st.rerun()
                        elif len(st.session_state.seq_user) == len(st.session_state.seq_target):
                            # Level pass
                            if st.session_state.seq_level >= 4:
                                st.success("🎉 Amazing! You completed all levels!")
                                time.sleep(1.5)
                                st.session_state.seq_phase = 'done'
                            else:
                                st.success("✅ Correct! Next level...")
                                st.session_state.seq_level += 1
                                st.session_state.seq_target.append(random.choice(list(COLORS.keys())))
                                st.session_state.seq_user = []
                                time.sleep(1.5)
                                st.session_state.seq_phase = 'show'
                            st.rerun()
                        else:
                            # Partial correct click! Rerun to update the progress display.
                            st.rerun()
            elif sp == 'done':
                lvl_score = (st.session_state.seq_level / 4) * 100
                score = max(0, min(100, lvl_score - st.session_state.seq_mistakes * 10))
                st.session_state.cg_scores['sequence'] = round(score)
                if st.button("Next Game ➜", use_container_width=True):
                    st.session_state.cg_screen = 'game_odd'
                    st.rerun()

        # ── 5. ODD ONE OUT ──
        elif s == 'game_odd':
            st.markdown("## 🔍 Odd One Out")
            st.write("Which one does NOT belong?")
            
            ROUNDS = [
                {'prompt': 'Three are fruits!', 'items': ['🍎', '🍌', '🍇', '🚗'], 'odd': '🚗'},
                {'prompt': 'Three are school supplies!', 'items': ['📚', '✏️', '🖊️', '🎸'], 'odd': '🎸'},
                {'prompt': 'Three are animals!', 'items': ['🐶', '🐱', '🐦', '🌺'], 'odd': '🌺'},
            ]
            
            if 'odd_round' not in st.session_state:
                st.session_state.odd_round = 0
                st.session_state.odd_correct = 0
                
            r = st.session_state.odd_round
            if r < len(ROUNDS):
                q = ROUNDS[r]
                st.info(q['prompt'])
                
                cols = st.columns(2)
                for i, item in enumerate(q['items']):
                    with cols[i%2]:
                        if st.button(item, key=f"odd_{r}_{i}", use_container_width=True):
                            if item == q['odd']:
                                st.session_state.odd_correct += 1
                                st.success("Correct!")
                            else:
                                st.error("Wrong!")
                            time.sleep(1)
                            st.session_state.odd_round += 1
                            st.rerun()
            else:
                score = round((st.session_state.odd_correct / len(ROUNDS)) * 100)
                st.session_state.cg_scores['odd'] = score
                st.success(f"Score: {score}/100")
                if st.button("Next Game ➜", use_container_width=True):
                    st.session_state.cg_screen = 'game_story'
                    st.rerun()

        # ── 6. STORY RECALL ──
        elif s == 'game_story':
            st.markdown("## 📖 Story Recall")
            
            if 'st_phase' not in st.session_state:
                st.session_state.st_phase = 'read'
                st.session_state.st_correct = 0
                
            sp = st.session_state.st_phase
            
            if sp == 'read':
                st.info("Listen to the story carefully!")
                st.markdown("""
                <div style='background:#1f2937; padding:20px; border-radius:12px; margin-bottom:20px;'>
                    <h3 style='color:#60a5fa;'>A Morning Walk</h3>
                    <p style='font-size:1.2rem; line-height:1.6;'>Maria woke up early on a sunny Tuesday morning. She put on her blue shoes and walked to the park nearby. She saw a red bench near a big oak tree and sat there for a few minutes, enjoying the birds singing.</p>
                </div>
                """, unsafe_allow_html=True)
                
                if st.button("I'm Ready 🧠", use_container_width=True):
                    st.session_state.st_phase = 'q1'
                    st.rerun()
                    
            elif sp == 'q1':
                st.markdown("### What day did Maria go for a walk? 📅")
                
                def p1():
                    ans = st.session_state.stq1
                    if ans != "Select":
                        if ans == "Tuesday": st.session_state.st_correct += 1
                        st.session_state.st_phase = 'q2'

                st.radio("", ["Select", "Monday", "Tuesday", "Wednesday", "Saturday"], index=0, key="stq1", on_change=p1)

            elif sp == 'q2':
                st.markdown("### What color were Maria's shoes? 👟")
                
                def p2():
                    ans = st.session_state.stq2
                    if ans != "Select":
                        if ans == "Blue": st.session_state.st_correct += 1
                        st.session_state.st_phase = 'q3'

                st.radio("", ["Select", "Red", "Green", "Blue", "White"], index=0, key="stq2", on_change=p2)

            elif sp == 'q3':
                st.markdown("### Where did Maria sit in the park? 🪑")
                
                def p3():
                    ans = st.session_state.stq3
                    if ans != "Select":
                        if ans == "On a red bench": st.session_state.st_correct += 1
                        score = round((st.session_state.st_correct / 3) * 100)
                        st.session_state.cg_scores['story'] = score
                        st.session_state.cg_screen = 'result'

                st.radio("", ["Select", "On a red bench", "On the grass", "On a swing", "On a rock"], index=0, key="stq3", on_change=p3)

        # ── RESULTS SCREEN ──
        elif s == 'result':
            # Stop the camera immediately on game end
            if st.session_state.cg_cam_running:
                st.session_state.cg_cam_running = False
                if 'cg_cap' in st.session_state and st.session_state.cg_cap is not None:
                    st.session_state.cg_cap.release()
                    st.session_state.cg_cap = None
            
            st.markdown("<h1 style='text-align: center; color: #a78bfa; font-size: 3rem;'>🏁 Test Complete!</h1>", unsafe_allow_html=True)
            st.markdown(f"<p style='text-align: center; color: #8b949e; font-size: 1.2rem; margin-bottom: 2rem;'>Well done, {st.session_state.cg_patient}! Here are your results.</p>", unsafe_allow_html=True)
            
            # Calculate Dominant Emotion per game
            game_emotions = {}
            if 'cg_game_emotions' in st.session_state:
                for game, det_list in st.session_state.cg_game_emotions.items():
                    if det_list:
                        cnt = defaultdict(int)
                        for d in det_list: cnt[d] += 1
                        game_emotions[game] = max(cnt, key=cnt.get)
                    else:
                        game_emotions[game] = "None"
                        
            # Overall Dominant Emotion
            overall_emotion = "None"
            if st.session_state.get('cg_detections'):
                overall_cnt = defaultdict(int)
                for frame_dets in st.session_state.cg_detections:
                    for lbl, _ in frame_dets:
                        overall_cnt[lbl] += 1
                if overall_cnt:
                    overall_emotion = max(overall_cnt, key=overall_cnt.get)
            
            sc = st.session_state.cg_scores
            # Weighted calculation
            reaction = sc.get('reaction', 0)
            orientation = sc.get('orientation', 0)
            memory = sc.get('memory', 0)
            sequence = sc.get('sequence', 0)
            odd = sc.get('odd', 0)
            story = sc.get('story', 0)
            
            final_score = round(
                reaction * 0.15 + orientation * 0.20 + memory * 0.20 + 
                sequence * 0.15 + odd * 0.15 + story * 0.15
            )
            risk, _ = get_risk_level(final_score)
            
            # Display Score
            st.markdown(f"""
            <div style="background:#161b22; border:1px solid #30363d; border-radius:16px; padding:30px; text-align:center; margin-bottom:20px;">
                <div style="width:150px; height:150px; border-radius:50%; border:8px solid {'#34d399' if risk=='Normal' else '#facc15' if risk=='Mild Risk' else '#f87171'}; display:flex; align-items:center; justify-content:center; margin:0 auto 20px auto; flex-direction:column;">
                    <span style="font-size:3rem; font-weight:bold; color:white;">{final_score}</span>
                    <span style="color:#8b949e;">/ 100</span>
                </div>
                <div style="display:inline-block; padding:8px 20px; background:#21262d; border-radius:20px; font-weight:bold; font-size:1.2rem; color:{'#34d399' if risk=='Normal' else '#facc15' if risk=='Mild Risk' else '#f87171'};">
                    {risk}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Save button DB
            if not st.session_state.get('saved_to_db', False):
                if db_connected:
                    try:
                        logger.info("Saving session for patient %s", st.session_state.cg_patient)
                        session_collection.insert_one({
                            "patientId": st.session_state.cg_patient,
                            "timestamp": datetime.datetime.now(),
                            "finalScore": final_score,
                            "riskLevel": risk,
                            "scores": sc,
                            "gameEmotions": game_emotions,
                            "overallEmotion": overall_emotion
                        })
                        st.session_state.saved_to_db = True
                        st.success("Session saved securely to MongoDB!")
                        logger.info("Session saved successfully")
                    except Exception as e:
                        logger.error("Error saving session to MongoDB", exc_info=True)
                        st.error(f"Failed to save to MongoDB: {e}")
                else:
                    st.error("MongoDB not connected. Start MongoDB on localhost:27017 to save results.")
                    logger.warning("Attempted to save session while DB disconnected")
            
            st.markdown("### Score Breakdown")
            metrics = [
                ("Reaction Time", "⚡", reaction, "15%", "reaction"),
                ("Orientation", "🧭", orientation, "20%", "orientation"),
                ("Memory Match", "🃏", memory, "20%", "memory"),
                ("Sequence", "🎨", sequence, "15%", "sequence"),
                ("Reasoning", "🔍", odd, "15%", "odd"),
                ("Story Recall", "📖", story, "15%", "story")
            ]
            
            for label, emoji, scoreval, weight, game_key in metrics:
                emot = game_emotions.get(game_key, 'N/A')
                st.markdown(f"""
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:5px;">
                    <span style="font-weight:bold;">{emoji} {label}</span>
                    <div style="text-align:right;">
                        <span style="color:#a78bfa; margin-right:15px; font-size:0.9rem;">State: {emot}</span>
                        <span style="color:#8b949e; margin-right:10px; font-size:0.9rem;">{weight}</span>
                        <span style="font-weight:bold; color:#34d399;">{scoreval}</span>
                    </div>
                </div>
                <div style="height:12px; background:#21262d; border-radius:6px; overflow:hidden; margin-bottom:15px;">
                    <div style="height:100%; width:{scoreval}%; background:linear-gradient(90deg, #7c3aed, #2563eb); border-radius:6px;"></div>
                </div>
                """, unsafe_allow_html=True)
            
            # Display overall dominant state under the metrics
            st.markdown(f"<p style='text-align:center; color:#c9d1d9; font-size:1.1rem; margin-top:20px;'>Overall Dominant State: <strong style='color:#a78bfa;'>{overall_emotion}</strong></p>", unsafe_allow_html=True)
                
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔄 Take Test Again", use_container_width=True, type="primary"):
                for k in list(st.session_state.keys()):
                    if k.startswith('cg_') or k.startswith('react_') or k.startswith('mem_') or k.startswith('seq_') or k.startswith('odd_') or k.startswith('st_') or k == 'saved_to_db':
                        del st.session_state[k]
                st.rerun()

    # ─────────────────────────────────────────────────────────────
    # END-OF-SCRIPT CAMERA LOOP
    # We place this at the very end so that the rest of the UI (the game)
    # renders FIRST. Then Streamlit enters the webcam streaming loop, meaning
    # the frontend still processes button clicks (which interrupt this loop)!
    # ─────────────────────────────────────────────────────────────
    if st.session_state.cg_cam_running:
        from ultralytics import YOLO
        import cv2
        import numpy as np
        
        @st.cache_resource
        def get_model():
            import os
            model_path = os.path.join(os.path.dirname(__file__), "runs", "detect", "train", "weights", "best.pt")
            return YOLO(model_path)
        
        model = get_model()
        
        # Keep capture object in session state so we don't reopen it constantly
        if 'cg_cap' not in st.session_state or st.session_state.cg_cap is None:
            st.session_state.cg_cap = cv2.VideoCapture(0)
            
        cap = st.session_state.cg_cap
        
        if not cap.isOpened():
            cam_placeholder.markdown("""
            <div style="width:100%; aspect-ratio:4/3; background:#0d1117; border-radius:8px; border:2px dashed #f87171; display:flex; align-items:center; justify-content:center; color:#f87171; margin-bottom:10px;">
                ❌ Cannot access webcam
            </div>
            """, unsafe_allow_html=True)
            st.session_state.cg_cam_running = False
        else:
            class_names = list(model.names.values())
            
            try:
                while st.session_state.cg_cam_running:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                # Predict
                results = model.predict(source=frame, conf=0.25, save=False, verbose=False)
                annotated = results[0].plot()
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                
                # Render Stream
                cam_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)
                
                # Compute Stats
                frame_idx = len(st.session_state.cg_timeline)
                detections = []
                frame_detections_tuples = []
                raw_labels = []
                
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    label_name = model.names[cls_id]
                    detections.append(label_name)
                    frame_detections_tuples.append((label_name, conf))
                    raw_labels.append(f"<b>{label_name}</b> <code>{conf:.2f}</code>")
                    
                st.session_state.cg_detections.append(frame_detections_tuples)
                
                # Update per-game emissions map
                if 'cg_screen' in st.session_state and st.session_state.cg_screen.startswith('game_'):
                    game_key = st.session_state.cg_screen.replace('game_', '')
                    if 'cg_game_emotions' not in st.session_state:
                        st.session_state.cg_game_emotions = defaultdict(list)
                    st.session_state.cg_game_emotions[game_key].extend(detections)
                    
                cnt = defaultdict(int)
                for label in detections:
                    cnt[label] += 1
                
                tick = {"frame": frame_idx}
                for cls in class_names:
                    tick[cls] = cnt.get(cls, 0)
                st.session_state.cg_timeline.append(tick)
                    
                total = sum(cnt.values())
                dominant = max(cnt, key=cnt.get) if cnt else "None"
                
                # Update Labels 
                if raw_labels:
                    label_md = " &nbsp;|&nbsp; ".join(raw_labels)
                    labels_placeholder.markdown(f'<div style="color:#a78bfa;font-size:0.95rem;margin-bottom:15px;min-height:24px;">{label_md}</div>', unsafe_allow_html=True)
                else:
                    labels_placeholder.markdown('<div style="color:#8b949e;font-size:0.9rem;margin-bottom:15px;min-height:24px;">No detection</div>', unsafe_allow_html=True)
                
                # Update Stats
                stats_placeholder.markdown(f"""
                <div style="color:#c9d1d9; font-size:15px; background: #0d1117; padding: 10px; border-radius: 8px;">
                    <div style="display:flex; justify-content:space-between; margin-bottom:5px;"><span>Dominant State:</span> <strong style="color:#a78bfa">{dominant}</strong></div>
                    <div style="display:flex; justify-content:space-between;"><span>Current Hits:</span> <strong style="color:#60a5fa">{total}</strong></div>
                </div>
                """, unsafe_allow_html=True)
                time.sleep(0.03) # Cap at ~30 FPS
            finally:
                if 'cg_cap' in st.session_state and st.session_state.cg_cap is not None:
                    st.session_state.cg_cap.release()
                    st.session_state.cg_cap = None

