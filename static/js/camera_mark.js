// camera_mark.js
const startMarkBtn = document.getElementById("startMarkBtn");
const stopMarkBtn = document.getElementById("stopMarkBtn");
const markVideo = document.getElementById("markVideo");
const markStatus = document.getElementById("markStatus");
const recognizedList = document.getElementById("recognizedList");
const subjectInput = document.getElementById("subjectInput");
const markChallenge = document.getElementById("markChallenge");

let markStream = null;
let markInterval = null;
let recognizedIds = new Set();
let lastRecognizedAt = 0;

// --- Simple liveness detector using MediaPipe Face Mesh ---
let faceMesh = null;
let lastEyeOpen = null; // track eye state changes to detect blink
let blinkedRecently = false;
let lastMotionTime = 0;
let lastLandmarks = null;
let mouthOpenRecently = false;
let livenessSatisfied = false;
let challenge = null; // {type: 'blink2'|'mouthOpen', done: false}

function pickChallenge(){
  const options = [ {type:'blink2', text:'Please blink twice'}, {type:'mouthOpen', text:'Please open your mouth'} ];
  challenge = options[Math.floor(Math.random()*options.length)];
  challenge.done = false;
  if (markChallenge) markChallenge.innerText = `Liveness challenge: ${challenge.text}`;
}

function setupFaceMesh() {
  if (faceMesh) return;
  if (typeof FaceMesh === 'undefined') {
    console.error('MediaPipe Face Mesh script not loaded');
    markStatus.innerText = 'Error loading liveness module. Check network and reload the page.';
    return;
  }
  faceMesh = new FaceMesh({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`
  });
  faceMesh.setOptions({
    maxNumFaces: 1,
    refineLandmarks: true,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
  });
  faceMesh.onResults(onFaceResults);
}

function eyeAspectRatio(landmarks, left=true) {
  // Use basic EAR approximation from face mesh indices
  // Left eye landmarks (rough): 33, 160, 158, 133, 153, 144
  // Right eye landmarks: 263, 387, 385, 362, 380, 373
  const idx = left ? [33,160,158,133,153,144] : [263,387,385,362,380,373];
  const p = idx.map(i => landmarks[i]);
  const dist = (a,b) => Math.hypot(a.x-b.x, a.y-b.y);
  const ear = (dist(p[1],p[5]) + dist(p[2],p[4])) / (2.0 * dist(p[0],p[3]));
  return ear;
}

function onFaceResults(results) {
  const lm = results.multiFaceLandmarks && results.multiFaceLandmarks[0];
  if (!lm) return;
  // Blink detection via EAR threshold crossing
  const leftEAR = eyeAspectRatio(lm, true);
  const rightEAR = eyeAspectRatio(lm, false);
  const ear = (leftEAR + rightEAR) / 2;
  const eyeOpenNow = ear > 0.22; // heuristic threshold
  if (lastEyeOpen === null) lastEyeOpen = eyeOpenNow;
  if (lastEyeOpen && !eyeOpenNow) {
    // closing started
  }
  if (!lastEyeOpen && eyeOpenNow) {
    // reopened after closed => blink
    blinkedRecently = true;
    setTimeout(() => { blinkedRecently = false; }, 3000);
  }
  lastEyeOpen = eyeOpenNow;

  // Simple head motion check (landmark displacement)
  if (lastLandmarks) {
    let sum = 0;
    const n = Math.min(lm.length, 50); // sample first 50 points
    for (let i=0;i<n;i++) {
      const a = lm[i];
      const b = lastLandmarks[i];
      sum += Math.hypot(a.x-b.x, a.y-b.y);
    }
    const avgDisp = sum / n;
    if (avgDisp > 0.002) {
      lastMotionTime = Date.now();
    }
  } else {
    lastMotionTime = Date.now();
  }
  lastLandmarks = lm;

  // Mouth open detection using upper/lower lip distance
  const upperIdx = 13; // upper lip
  const lowerIdx = 14; // lower lip
  const md = Math.hypot(lm[upperIdx].x - lm[lowerIdx].x, lm[upperIdx].y - lm[lowerIdx].y);
  if (md > 0.02) {
    mouthOpenRecently = true;
    setTimeout(()=> { mouthOpenRecently = false; }, 3000);
  }

  // Check challenge completion
  if (challenge && !challenge.done) {
    if (challenge.type === 'blink2') {
      // require two blinks within window
      // simple counter: count transitions from closed->open
      challenge._count = challenge._count || 0;
      if (!eyeOpenNow && lastEyeOpen === false) {
        // still closed
      }
      // we already incremented on open; ensure we don't overcount
      if (blinkedRecently) {
        challenge._count++;
        blinkedRecently = false; // consume event
      }
      if (challenge._count >= 2) challenge.done = true;
    } else if (challenge.type === 'mouthOpen') {
      if (mouthOpenRecently) { challenge.done = true; }
    }
    if (challenge.done) {
      livenessSatisfied = true;
      if (markChallenge) markChallenge.innerText = 'Liveness challenge passed';
      // notify server; no need to await
      fetch('/liveness_passed', {method:'POST'}).catch(()=>{});
      // expire liveness after 15s
      setTimeout(()=>{ livenessSatisfied = false; pickChallenge(); }, 15000);
    }
  }
}

startMarkBtn.addEventListener("click", async () => {
  const subj = (subjectInput?.value || '').trim();
  if (!subj) {
    alert('Please enter/select a subject first.');
    return;
  }
  startMarkBtn.disabled = true;
  stopMarkBtn.disabled = false;
  try {
    markStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    markVideo.srcObject = markStream;
    await markVideo.play();
    markStatus.innerText = "Scanning...";
    setupFaceMesh();
    pickChallenge();
    // kick off a render loop to feed frames to FaceMesh
    async function feedFaceMesh(){
      if (!markStream || !faceMesh || markVideo.readyState < 2) { // HAVE_CURRENT_DATA
        requestAnimationFrame(feedFaceMesh);
        return;
      }
      await faceMesh.send({ image: markVideo });
      requestAnimationFrame(feedFaceMesh);
    }
    requestAnimationFrame(feedFaceMesh);
    markInterval = setInterval(captureAndRecognize, 1200);
  } catch (err) {
    alert("Camera error: " + err.message);
    startMarkBtn.disabled = false;
    stopMarkBtn.disabled = true;
  }
});

stopMarkBtn.addEventListener("click", () => {
  if (markInterval) clearInterval(markInterval);
  if (markStream) markStream.getTracks().forEach(t => t.stop());
  startMarkBtn.disabled = false;
  stopMarkBtn.disabled = true;
  markStatus.innerText = "Stopped";
});

async function captureAndRecognize() {
  // gate on liveness: require active challenge solved AND motion within last 3s
  const now = Date.now();
  const motionOk = (now - lastMotionTime) < 3000;
  if (!livenessSatisfied || !motionOk) {
    markStatus.innerText = "Liveness check: complete the challenge and move your head.";
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = markVideo.videoWidth || 640;
  canvas.height = markVideo.videoHeight || 480;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(markVideo, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise(r => canvas.toBlob(r, "image/jpeg", 0.85));
  const fd = new FormData();
  fd.append("image", blob, "snap.jpg");
  // also send burst frames for server-side liveness
  try {
    for (let i=0;i<4;i++) {
      await new Promise(res => setTimeout(res, 80)); // sample ~80ms apart
      ctx.drawImage(markVideo, 0, 0, canvas.width, canvas.height);
      const b = await new Promise(r => canvas.toBlob(r, "image/jpeg", 0.6));
      if (b) fd.append("frames[]", b, `f${i}.jpg`);
    }
  } catch {}
  const subj = (subjectInput?.value || '').trim();
  if (subj) fd.append('subject', subj);
  try {
    const res = await fetch("/recognize_face", { method: "POST", body: fd });
    const j = await res.json();
    if (j.recognized) {
      markStatus.innerText = `Recognized: ${j.name} (conf ${Math.round(j.confidence*100)}%)`;
      if (!recognizedIds.has(j.student_id)) {
        recognizedIds.add(j.student_id);
        const li = document.createElement("li");
        li.className = "list-group-item";
        li.innerText = `${j.name} — ${new Date().toLocaleTimeString()}`;
        recognizedList.prepend(li);

        // After a successful new mark, pause scanning for 5s to prevent rapid duplicates
        lastRecognizedAt = Date.now();
        if (markInterval) {
          clearInterval(markInterval);
          markInterval = null;
        }
        setTimeout(() => {
          if (!markInterval && markStream) {
            markInterval = setInterval(captureAndRecognize, 1200);
          }
        }, 5000);
      }

      // If already marked for today, inform the user once, but don't append duplicate list entries
      if (j.already_marked) {
        markStatus.innerText = `${j.name} already marked today.`;
      }
    } else {
      if (j.error) markStatus.innerText = `Not recognized: ${j.error}`;
      else markStatus.innerText = `Not recognized`;
    }
  } catch (err) {
    console.error(err);
  }
}
