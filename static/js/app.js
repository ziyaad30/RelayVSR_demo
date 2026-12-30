const $ = id => document.getElementById(id);
let selectedFile = null, pollTimer = null;

// Persist only UI settings in this browser. Uploaded video files are never stored.
const SETTINGS_KEY = "framework.beta.settings.v1";
const settingIds = ["fidelity", "strength", "backgroundEnhance", "outputResolution", "backgroundStrength", "frameLimit"];

function saveSettings() {
  const settings = {
    fidelity: $("fidelity").value,
    strength: $("strength").value,
    backgroundEnhance: $("backgroundEnhance").checked,
    outputResolution: $("outputResolution").value,
    backgroundStrength: $("backgroundStrength").value,
    frameLimit: $("frameLimit").value
  };
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); }
  catch (_) { /* Storage may be disabled or unavailable in private browsing. */ }
}

function restoreSettings() {
  let settings;
  try {
    const saved = localStorage.getItem(SETTINGS_KEY);
    if (!saved) return;
    settings = JSON.parse(saved);
    if (!settings || typeof settings !== "object" || Array.isArray(settings)) return;
  } catch (_) { return; }

  if (typeof settings.fidelity === "string" && Number.isFinite(Number(settings.fidelity)) && Number(settings.fidelity) >= 0 && Number(settings.fidelity) <= 1) $("fidelity").value = settings.fidelity;
  if (typeof settings.strength === "string" && Number.isFinite(Number(settings.strength)) && Number(settings.strength) >= 0 && Number(settings.strength) <= 1) $("strength").value = settings.strength;
  if (typeof settings.backgroundEnhance === "boolean") $("backgroundEnhance").checked = settings.backgroundEnhance;
  if (settings.outputResolution === "original" || settings.outputResolution === "2x") $("outputResolution").value = settings.outputResolution;
  if (typeof settings.backgroundStrength === "string" && Number.isFinite(Number(settings.backgroundStrength)) && Number(settings.backgroundStrength) >= 0 && Number(settings.backgroundStrength) <= 1) $("backgroundStrength").value = settings.backgroundStrength;
  if (typeof settings.frameLimit === "string" && /^\d+$/.test(settings.frameLimit) && Number(settings.frameLimit) <= 1000000) $("frameLimit").value = settings.frameLimit;

  ["fidelity", "strength", "backgroundStrength"].forEach(id => {
    $(id + "Value").textContent = Number($(id).value).toFixed(2);
  });
}

restoreSettings();
settingIds.forEach(id => {
  const eventName = id === "backgroundEnhance" || id === "outputResolution" ? "change" : "input";
  $(id).addEventListener(eventName, saveSettings);
});
function toast(message){const el=$("toast");el.textContent=message;el.classList.add("show");setTimeout(()=>el.classList.remove("show"),3800)}
function bytes(value){if(!value)return "0 B";const units=["B","KB","MB","GB"],i=Math.min(Math.floor(Math.log(value)/Math.log(1024)),3);return (value/Math.pow(1024,i)).toFixed(i?1:0)+" "+units[i]}
function chooseFile(file){if(!file)return;if(!/\.(mp4|mov|mkv|webm|avi)$/i.test(file.name)){toast("Choose an MP4, MOV, MKV, WEBM or AVI video.");return}selectedFile=file;$("dropTitle").textContent="Video selected";$("dropSubtitle").textContent="Ready for restoration";$("fileName").textContent=file.name;$("fileSize").textContent=bytes(file.size)+" · ready to process";$("fileRow").classList.remove("hidden");$("startButton").disabled=false}
$("videoInput").addEventListener("change",e=>chooseFile(e.target.files[0]));
$("removeFile").addEventListener("click",()=>{selectedFile=null;$("videoInput").value="";$("fileRow").classList.add("hidden");$("dropTitle").textContent="Drop your video here";$("dropSubtitle").innerHTML='or <em>browse files</em> from your computer';$("startButton").disabled=true});
["dragenter","dragover"].forEach(n=>$("dropzone").addEventListener(n,e=>{e.preventDefault();$("dropzone").classList.add("dragover")}));
["dragleave","drop"].forEach(n=>$("dropzone").addEventListener(n,e=>{e.preventDefault();$("dropzone").classList.remove("dragover")}));
$("dropzone").addEventListener("drop",e=>chooseFile(e.dataTransfer.files[0]));
["fidelity","strength","backgroundStrength"].forEach(id=>$(id).addEventListener("input",()=>$(id+"Value").textContent=Number($(id).value).toFixed(2)));
function busy(value){$("startButton").disabled=value||!selectedFile;$("startButton").innerHTML=value?'<span class="run-icon">◌</span>Restoration running…':'<span class="run-icon">▶</span>Start restoration<span class="button-arrow">↗</span>'}
function safe(value){return String(value).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
function render(data){const state=data.state||"idle",chip=$("statusChip");chip.className="status-chip "+state;chip.innerHTML="<i></i>"+state.toUpperCase();$("statusMessage").textContent=data.message||"Ready when you are.";$("progressFill").style.width=(data.progress||0)+"%";$("progressPercent").textContent=(data.progress||0)+"%";$("progressLabel").textContent=state==="running"?"PROCESSING FRAMES":state==="complete"?"PROCESSING COMPLETE":state==="error"?"JOB FAILED":"WAITING FOR INPUT";$("frameMetric").textContent=data.total?data.current+"/"+data.total:"—";$("faceMetric").textContent=data.faces?data.faces.toLocaleString():"—";if(state==="running"){if(data.current>0&&data.total>data.current&&data.started){const elapsed=Math.max(0,Date.now()/1000-data.started);const remaining=Math.max(0,Math.ceil((elapsed/data.current)*(data.total-data.current)));$("timeMetric").textContent="~"+Math.floor(remaining/60)+":"+String(remaining%60).padStart(2,"0")}else{$("timeMetric").textContent="Calculating…"}}else if(state==="complete"){$("timeMetric").textContent="00:00"}else{$("timeMetric").textContent="—"}if(data.logs&&data.logs.length){$("jobLog").innerHTML=data.logs.map(line=>"<div>› "+safe(line)+"</div>").join("");$("jobLog").scrollTop=$("jobLog").scrollHeight}if(state==="complete"){$("outputEmpty").classList.add("hidden");$("outputReady").classList.remove("hidden");$("outputPlayerWrap").classList.remove("hidden");const player=$("outputPlayer");const previewUrl="/api/preview?job="+encodeURIComponent(data.id||"")+"&v="+Date.now();if(player.dataset.src!==previewUrl){player.pause();player.src=previewUrl;player.dataset.src=previewUrl;player.load()}player.onloadedmetadata=()=>{$("videoMetadata").textContent=(player.videoWidth+" × "+player.videoHeight)+" · "+(Number.isFinite(player.duration)?Math.round(player.duration)+" sec":"video")+" · Original audio"};$("outputName").textContent=data.output||"restored_video.mp4";$("downloadButton").classList.remove("disabled");$("downloadButton").setAttribute("aria-disabled","false");busy(false);stopPolling()}else if(state==="error"){busy(false);stopPolling();if(data.error)toast(data.error)}}
function stopPolling(){if(pollTimer)clearInterval(pollTimer);pollTimer=null}
async function poll(){try{const response=await fetch("/api/status",{cache:"no-store"});render(await response.json())}catch(_){$("statusMessage").textContent="Connection to the local server was interrupted."}}
$("startButton").addEventListener("click",async()=>{if(!selectedFile)return;const form=new FormData();form.append("video",selectedFile);form.append("fidelity",$("fidelity").value);form.append("strength",$("strength").value);form.append("background_enhance",$("backgroundEnhance").checked?"1":"0");form.append("background_strength",$("backgroundStrength").value);form.append("output_resolution",$("outputResolution").value);const frameLimit=Number($("frameLimit").value);if(!Number.isInteger(frameLimit)||frameLimit<0||frameLimit>1000000){busy(false);toast("Frame limit must be a whole number from 0 to 1,000,000.");return}form.append("max_frames",String(frameLimit));busy(true);$("outputEmpty").classList.remove("hidden");$("outputReady").classList.add("hidden");$("outputPlayerWrap").classList.add("hidden");const oldPlayer=$("outputPlayer");oldPlayer.pause();oldPlayer.removeAttribute("src");oldPlayer.dataset.src="";$("downloadButton").classList.add("disabled");$("downloadButton").setAttribute("aria-disabled","true");$("jobLog").innerHTML='<div class="log-empty">Starting local CodeFormer process…</div>';try{const response=await fetch("/api/jobs",{method:"POST",body:form}),data=await response.json();if(!response.ok)throw new Error(data.error||"Could not start the job.");await poll();stopPolling();pollTimer=setInterval(poll,900)}catch(error){busy(false);toast(error.message)}});
poll();
