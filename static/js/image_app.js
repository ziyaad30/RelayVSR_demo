const $ = id => document.getElementById(id);
let selectedFile = null, pollTimer = null;
const SETTINGS_KEY = "framework.image.settings.v1";
const settingIds = ["fidelity", "faceStrength", "esrganStrength"];

function saveSettings() {
  const values = {};
  settingIds.forEach(id => values[id] = $(id).value);
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(values)); } catch (_) {}
}
function restoreSettings() {
  try {
    const values = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "null");
    if (!values || typeof values !== "object") return;
    settingIds.forEach(id => {
      const n = Number(values[id]);
      const el = $(id);
      if (Number.isFinite(n) && n >= Number(el.min) && n <= Number(el.max)) el.value = String(n);
      $(id + "Value").textContent = Number(el.value).toFixed(2);
    });
  } catch (_) {}
}
restoreSettings();
settingIds.forEach(id => $(id).addEventListener("input", () => {
  $(id + "Value").textContent = Number($(id).value).toFixed(2);
  saveSettings();
}));
function toast(message) { const el=$("toast"); el.textContent=message; el.classList.add("show"); setTimeout(()=>el.classList.remove("show"),3800); }
function bytes(value) { if(!value)return "0 B"; const u=["B","KB","MB","GB"],i=Math.min(Math.floor(Math.log(value)/Math.log(1024)),3); return (value/Math.pow(1024,i)).toFixed(i?1:0)+" "+u[i]; }
function chooseFile(file) {
  if(!file)return;
  if(!/\.(png|jpe?g|webp|bmp|tiff?)$/i.test(file.name)){toast("Choose a PNG, JPG, WEBP, BMP or TIFF image.");return;}
  if(file.size>100*1024*1024){toast("Image exceeds the 100 MB upload limit.");return;}
  selectedFile=file;
  $("dropTitle").textContent="Image selected";
  $("dropSubtitle").textContent="Ready for enhancement";
  $("fileName").textContent=file.name;
  $("fileSize").textContent=bytes(file.size)+" · ready to process";
  $("fileRow").classList.remove("hidden");
  $("startButton").disabled=false;
}
$("imageInput").addEventListener("change",e=>chooseFile(e.target.files[0]));
$("removeFile").addEventListener("click",()=>{selectedFile=null;$("imageInput").value="";$("fileRow").classList.add("hidden");$("dropTitle").textContent="Drop your image here";$("dropSubtitle").innerHTML='or <em>browse files</em> from your computer';$("startButton").disabled=true;});
["dragenter","dragover"].forEach(n=>$("dropzone").addEventListener(n,e=>{e.preventDefault();$("dropzone").classList.add("dragover");}));
["dragleave","drop"].forEach(n=>$("dropzone").addEventListener(n,e=>{e.preventDefault();$("dropzone").classList.remove("dragover");}));
$("dropzone").addEventListener("drop",e=>chooseFile(e.dataTransfer.files[0]));
function busy(v){$("startButton").disabled=v||!selectedFile;$("startButton").innerHTML=v?'<span class="run-icon">◌</span>Enhancement running…':'<span class="run-icon">▶</span>Enhance image<span class="button-arrow">↗</span>';}
function stopPolling(){if(pollTimer)clearInterval(pollTimer);pollTimer=null;}
function render(data) {
  const state=data.state||"idle",chip=$("statusChip");
  chip.className="status-chip "+state;chip.innerHTML="<i></i>"+state.toUpperCase();
  $("statusMessage").textContent=data.message||"Ready when you are.";
  $("progressFill").style.width=(data.progress||0)+"%";
  $("progressPercent").textContent=(data.progress||0)+"%";
  $("progressLabel").textContent=state==="running"?"ENHANCING IMAGE":state==="complete"?"ENHANCEMENT COMPLETE":state==="error"?"JOB FAILED":"WAITING FOR INPUT";
  $("faceMetric").textContent=String(data.faces||0);
  $("inputMetric").textContent=data.input_width?data.input_width+" × "+data.input_height:"—";
  $("outputMetric").textContent=data.output_width?data.output_width+" × "+data.output_height:"—";
  if(state==="complete"){
    $("outputEmpty").classList.add("hidden");$("outputReady").classList.remove("hidden");
    $("originalPreview").src="/api/input-preview?job="+encodeURIComponent(data.id)+"&v="+Date.now();
    $("enhancedPreview").src="/api/preview?job="+encodeURIComponent(data.id)+"&v="+Date.now();
    $("downloadButton").classList.remove("disabled");$("downloadButton").setAttribute("aria-disabled","false");
    busy(false);stopPolling();
  } else if(state==="error"){busy(false);stopPolling();if(data.error)toast(data.error);}
}
async function poll(){try{const r=await fetch("/api/status",{cache:"no-store"});render(await r.json());}catch(_){$("statusMessage").textContent="Connection to the local server was interrupted.";}}
$("startButton").addEventListener("click",async()=>{
  if(!selectedFile)return;
  const form=new FormData();form.append("image",selectedFile);
  form.append("fidelity",$("fidelity").value);form.append("face_strength",$("faceStrength").value);form.append("esrgan_strength",$("esrganStrength").value);
  busy(true);$("outputEmpty").classList.remove("hidden");$("outputReady").classList.add("hidden");
  $("downloadButton").classList.add("disabled");$("downloadButton").setAttribute("aria-disabled","true");
  $("jobLog").innerHTML='<div class="log-empty">Starting local enhancement…</div>';
  try{const r=await fetch("/api/jobs",{method:"POST",body:form}),data=await r.json();if(!r.ok)throw new Error(data.error||"Could not start enhancement.");await poll();stopPolling();pollTimer=setInterval(poll,700);}
  catch(e){busy(false);toast(e.message);}
});
poll();