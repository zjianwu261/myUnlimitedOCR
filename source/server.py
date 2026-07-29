#!/usr/bin/env python3
"""
Unlimited OCR API Server
Baidu Unlimited-OCR 本地 API 服务

启动: python server.py --port 8000
调用: curl -X POST -F "image=@test.jpg" http://localhost:8000/ocr
"""

import argparse
import io
import json
import os
import re
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
import requests
import torch
from flask import Flask, request, jsonify, render_template_string, send_from_directory, send_file
from transformers import AutoModel, AutoTokenizer

app = Flask(__name__)

# --- 持久化输出目录 ---
# 输出目录：项目根目录下的 data/outputs
OUTPUT_BASE = Path(__file__).parent.parent / "data" / "outputs"
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

# --- LLM 润色配置（可启动参数覆盖） ---
POLISH_API_URL = "http://localhost:11434/v1/chat/completions"  # ollama 默认地址
POLISH_MODEL = "qwen2.5:7b"
POLISH_API_KEY = "na"  # ollama 不需要 key

# --- 全局变量，启动时加载模型 ---
model = None
tokenizer = None
DEVICE = "cuda"


def load_model(model_name: str = "baidu/Unlimited-OCR"):
    """加载 Unlimited-OCR 模型"""
    global model, tokenizer

    print(f"[INFO] 加载模型: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    print("[INFO] Tokenizer 加载完成")

    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    )
    model = model.eval().to(DEVICE)
    print(f"[INFO] 模型加载完成, 设备: {DEVICE}")

    # 显示显存使用
    allocated = torch.cuda.memory_allocated() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[INFO] 显存: {allocated:.1f}GB / {total:.1f}GB")


HOME_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Unlimited OCR</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,sans-serif;background:#0f172a;color:#e2e8f0;min-height:100vh;padding:20px}
.header{text-align:center;padding:20px 0 12px}
h1{font-size:1.8rem;background:linear-gradient(135deg,#60a5fa,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.sub{color:#94a3b8;font-size:.85rem}
.main-layout{display:flex;gap:16px;max-width:1400px;margin:0 auto;align-items:stretch;height:calc(100vh - 170px);min-height:480px}
.panel{background:#1e293b;border-radius:12px;border:1px solid #334155;display:flex;flex-direction:column;min-width:0;overflow:hidden}
.panel-left{width:360px;flex-shrink:0;overflow-y:auto}
.panel-right{flex:1}
@media(max-width:900px){.main-layout{flex-direction:column;height:auto}.panel-left{width:100%}.panel-right{min-height:60vh}}
.upload-zone{border:2px dashed #475569;border-radius:10px;padding:36px 24px;text-align:center;transition:all .2s;cursor:pointer;margin:16px}
.upload-zone:hover,.upload-zone.drag{border-color:#60a5fa;background:rgba(96,165,250,.05)}
.upload-zone svg{margin-bottom:8px;color:#64748b}
.upload-zone p{color:#94a3b8;font-size:.85rem}
.upload-zone .main{color:#cbd5e1;font-size:1rem;margin-bottom:2px}
input[type=file]{display:none}
.ctrl-row{display:flex;gap:8px;align-items:center;padding:0 16px 16px}
.ctrl-row select{flex:1;background:#0f172a;color:#e2e8f0;border:1px solid #475569;border-radius:8px;padding:8px 10px;font-size:.85rem}
.ctrl-row button{padding:8px 20px;background:linear-gradient(135deg,#3b82f6,#8b5cf6);color:#fff;border:none;border-radius:8px;font-size:.85rem;font-weight:600;cursor:pointer;white-space:nowrap}
.ctrl-row button:hover{opacity:.9}
.ctrl-row button:disabled{opacity:.4;cursor:not-allowed}
.api-row{display:flex;gap:8px;align-items:center;padding:0 16px 12px}
.api-row input{flex:1;background:#0f172a;color:#e2e8f0;border:1px solid #475569;border-radius:8px;padding:7px 10px;font-size:.8rem;font-family:'SF Mono',Monaco,monospace}
.api-row input::placeholder{color:#475569}
.paste-area{margin:0 16px;width:calc(100% - 32px);background:#0f172a;color:#e2e8f0;border:1px solid #475569;border-radius:8px;padding:10px;font-size:.85rem;line-height:1.5;min-height:90px;resize:vertical;font-family:inherit}
.paste-area::placeholder{color:#475569}
.api-row .hint{color:#475569;font-size:.7rem;white-space:nowrap}
.loading{display:none;text-align:center;padding:8px;color:#94a3b8;font-size:.85rem}
.spinner{width:20px;height:20px;border:2px solid #334155;border-top-color:#60a5fa;border-radius:50%;animation:spin .8s linear infinite;margin:0 auto 8px;display:inline-block;vertical-align:middle;margin-right:8px}
@keyframes spin{to{transform:rotate(360deg)}}
.section-label{font-size:.75rem;color:#64748b;text-transform:uppercase;letter-spacing:.05em;padding:10px 16px 4px}
.raw-box{margin:0 16px 16px;background:#0f172a;border:1px solid #334155;border-radius:8px;padding:14px;font-family:'SF Mono',Monaco,monospace;font-size:.8rem;line-height:1.6;white-space:pre-wrap;max-height:300px;overflow-y:auto;color:#94a3b8}
.render-box{flex:1;padding:24px 32px;overflow-y:auto;line-height:1.85;font-size:.92rem}
.render-box>*{max-width:820px;margin-left:auto;margin-right:auto}
.render-box h1{font-size:1.45rem;color:#f1f5f9;margin:20px auto 12px;padding-bottom:8px;border-bottom:1px solid #334155;-webkit-text-fill-color:#f1f5f9}
.render-box h2{font-size:1.2rem;color:#e2e8f0;margin:22px auto 10px;padding-bottom:6px;border-bottom:1px solid #273449}
.render-box h3{font-size:1.05rem;color:#cbd5e1;margin:16px auto 6px}
.render-box p{margin:10px auto;color:#cbd5e1}
.render-box strong{color:#f1f5f9}
.render-box table{border-collapse:collapse;width:100%;margin:14px auto;display:block;overflow-x:auto}
.render-box th,.render-box td{border:1px solid #334155;padding:8px 12px;text-align:left;font-size:.85rem}
.render-box th{background:#273449;color:#e2e8f0}
.render-box td{color:#aab6c8}
.render-box tr:nth-child(even) td{background:rgba(148,163,184,.04)}
.render-box .mermaid{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:14px;margin:14px auto;text-align:center}
.render-box ul,.render-box ol{padding-left:24px;margin:8px auto}
.render-box li{color:#cbd5e1;margin:4px 0}
.render-box code{background:#334155;padding:2px 6px;border-radius:4px;font-size:.8rem}
.render-box pre{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:14px;overflow-x:auto;font-size:.8rem;line-height:1.5}
.render-box blockquote{border-left:3px solid #60a5fa;padding-left:14px;color:#94a3b8;margin:10px auto}
.render-box img{max-width:100%;border-radius:6px}
.render-box hr{border:none;border-top:1px solid #334155;margin:16px auto}
.render-placeholder{color:#475569;text-align:center;padding:60px 20px;font-size:.9rem}
.toast{position:fixed;top:20px;left:50%;transform:translateX(-50%);background:#22c55e;color:#fff;padding:8px 20px;border-radius:8px;font-size:.85rem;z-index:9999;transition:opacity .3s;opacity:1;pointer-events:none}
.toast.fade{opacity:0}
.stats-bar{font-size:.75rem;color:#60a5fa;display:flex;gap:10px;align-items:center;padding:0 16px 10px;flex-wrap:wrap}
.stats-dot{width:6px;height:6px;border-radius:50%;background:#22c55e;display:inline-block}
.stats-dot.off{background:#ef4444}
.history-list{padding:0 16px;max-height:260px;overflow-y:auto}
.history-item{padding:8px 12px;margin-bottom:4px;background:#0f172a;border:1px solid #1e293b;border-radius:6px;cursor:pointer;transition:all .15s;display:flex;justify-content:space-between;align-items:center}
.history-item:hover{border-color:#475569;background:#1a2332}
.history-item.active{border-color:#60a5fa}
.history-item .hi-name{font-size:.8rem;color:#cbd5e1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
.history-item .hi-time{font-size:.7rem;color:#475569;margin-left:8px;white-space:nowrap}
.history-item .hi-del{color:#475569;margin-left:6px;cursor:pointer;font-size:.75rem;padding:2px 6px;border-radius:4px}
.history-item .hi-del:hover{color:#ef4444;background:#3b1515}
.footer{text-align:center;padding:12px;color:#334155;font-size:.75rem}
.tab-row{display:flex;gap:0;padding:0 16px}
.tab-btn{background:none;border:none;color:#64748b;padding:6px 14px;cursor:pointer;font-size:.8rem;border-bottom:2px solid transparent}
.tab-btn.active{color:#60a5fa;border-bottom-color:#60a5fa}
</style>
</head>
<body>
<div class="header">
  <h1>Unlimited OCR</h1>
  <p class="sub">百度 Unlimited OCR · 图片/PDF 识别 · 文本润色 · 关键知识点解析</p>
</div>
<div class="main-layout">
  <!-- 左侧面板 -->
  <div class="panel panel-left" id="leftPanel">
    <div class="upload-zone" id="dropZone">
      <svg width="40" height="40" fill="none" stroke="currentColor" stroke-width="1.5" viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M17 8l-5-5-5 5M12 3v12"/></svg>
      <p class="main">点击或拖拽到此处上传</p>
      <p>图片 JPG/PNG 或 PDF 文档</p>
    </div>
    <input type="file" id="fileInput" accept="image/*,.pdf">
    <div class="ctrl-row">
      <select id="mode">
        <option value="gundam">Gundam 模式（密集文档）</option>
        <option value="base">Base 模式（通用）</option>
      </select>
      <button id="submitBtn" disabled>开始识别</button>
    </div>
    <div class="section-label">📝 或粘贴文本</div>
    <textarea class="paste-area" id="pasteText" placeholder="将文本粘贴到此处，同样可以润色与关键知识点解析"></textarea>
    <div class="ctrl-row" style="padding-top:8px">
      <input id="pasteTopic" placeholder="主题（可选，默认取首行）" style="flex:1;background:#0f172a;color:#e2e8f0;border:1px solid #475569;border-radius:8px;padding:8px 10px;font-size:.85rem">
      <button id="pasteBtn">导入文本</button>
    </div>
    <div class="api-row" id="apiRow" style="display:none">
      <input type="password" id="apiKey" placeholder="DeepSeek API Key: sk-xxx" autocomplete="off">
      <span class="hint">用于润色</span>
    </div>
    <div class="loading" id="loading"><span class="spinner"></span>识别中...</div>
    <div class="stats-bar" id="statsBar" style="display:none"></div>
    <div style="padding:0 16px 16px;display:flex;gap:8px;flex-wrap:wrap">
      <button class="tab-btn" id="settingsBtn" onclick="toggleSettings()" style="color:#64748b">⚙ 设置</button>
    </div>
    <div class="section-label">📋 历史记录</div>
    <div class="history-list" id="historyList">
      <div style="color:#334155;font-size:.8rem;padding:0 16px">暂无记录</div>
    </div>
    <button class="tab-btn" id="clearHistoryBtn" style="margin:8px 16px 16px;display:none;color:#ef4444" onclick="clearHistory()">🗑 清除记录</button>
  </div>
  <!-- 右侧面板 -->
  <div class="panel panel-right" id="rightPanel">
    <div class="tab-row" style="display:flex;justify-content:space-between;align-items:center">
      <div style="display:flex">
        <button class="tab-btn active" id="tabRaw" onclick="switchTab('raw')">原始文本</button>
        <button class="tab-btn" id="tabPolished" onclick="switchTab('polished')">润色排版</button>
        <button class="tab-btn" id="tabReport" onclick="switchTab('report')">关键知识点解析</button>
      </div>
      <div style="display:flex;gap:4px;align-items:center">
        <a class="tab-btn" id="downloadZipR" href="#" style="display:none;text-decoration:none;color:#22c55e">📦 打包下载</a>
        <button class="tab-btn" id="refreshBtn" style="display:none;color:#a78bfa" onclick="doRefresh()">🔄 刷新</button>
        <button class="tab-btn" id="copyBtnR" style="display:none" onclick="copyCurrent()">📋 复制</button>
      </div>
    </div>
    <div class="render-box" id="renderBox">
      <div class="render-placeholder">上传图片或 PDF，识别完成后结果将在这里显示</div>
    </div>
  </div>
</div>
<p class="footer">GPU · Unlimited OCR</p>
<script>
const dz=document.getElementById('dropZone'),fi=document.getElementById('fileInput'),
  btn=document.getElementById('submitBtn'),loading=document.getElementById('loading'),
  renderBox=document.getElementById('renderBox'),mode=document.getElementById('mode'),
  statsBar=document.getElementById('statsBar'),downloadZipR=document.getElementById('downloadZipR'),
  copyBtnR=document.getElementById('copyBtnR'),refreshBtn=document.getElementById('refreshBtn'),
  apiKeyInput=document.getElementById('apiKey'),apiRow=document.getElementById('apiRow');
let rawContent='', polishedContent='', reportContent='', currentTab='raw', currentTaskId='';
let polishBusy=false, reportBusy=false;

// --- 历史记录 ---
function loadHistory(){
  try{return JSON.parse(localStorage.getItem('ocr_history')||'[]')}catch(e){return[]}
}
function saveHistory(h){localStorage.setItem('ocr_history',JSON.stringify(h))}
function addHistory(name,taskId,text,downloadZipUrl){
  const h=loadHistory();
  h.unshift({name,taskId,text:text.substring(0,5000),downloadZip:downloadZipUrl,time:new Date().toLocaleString('zh-CN')});
  if(h.length>50)h.length=50;
  saveHistory(h);renderHistory();
}
function renderHistory(){
  const h=loadHistory(),el=document.getElementById('historyList'),cb=document.getElementById('clearHistoryBtn');
  if(!h.length){el.innerHTML='<div style="color:#334155;font-size:.8rem;padding:0 16px">暂无记录</div>';cb.style.display='none';return}
  cb.style.display='block';
  el.innerHTML=h.map((r,i)=>'<div class="history-item'+(r.taskId===currentTaskId?' active':'')+'" onclick="loadHistoryItem('+i+')"><span class="hi-name">'+escapeHtml(r.name)+'</span><span class="hi-time">'+r.time+'</span><span class="hi-del" onclick="event.stopPropagation();deleteHistoryItem('+i+')">×</span></div>').join('');
}
async function loadHistoryItem(i){
  const h=loadHistory(),r=h[i];if(!r)return;
  currentTaskId=r.taskId;
  rawContent='';polishedContent='';reportContent='';
  renderBox.innerHTML='<div class="render-placeholder">加载中...</div>';
  // 从服务器获取完整文本
  try{
    const resp=await fetch('/text/'+currentTaskId);
    const d=await resp.json();
    if(d.success&&d.texts){
      rawContent=d.texts['result.md']||Object.values(d.texts)[0]||'';
      polishedContent=d.texts['polished.md']||'';
      reportContent=d.texts['report.md']||'';
    }
  }catch(e){}
  if(!rawContent)rawContent=r.text||'';
  if(r.downloadZip){downloadZipR.href=r.downloadZip;downloadZipR.style.display='inline-block'}
  copyBtnR.style.display='inline-block';
  statsBar.style.display='none';
  // 若历史中有润色结果，显示润色 tab；否则显示原始 tab
  if(polishedContent){switchTab('polished')}else{switchTab('raw')}
  updateRender();renderHistory();
}
function deleteHistoryItem(i){
  const h=loadHistory();h.splice(i,1);saveHistory(h);
  if(h.length===0)currentTaskId='';
  renderHistory();
}
function clearHistory(){
  if(!confirm('确定清除全部历史记录？'))return;
  saveHistory([]);currentTaskId='';document.getElementById('clearHistoryBtn').style.display='none';
  renderHistory();
}
// 设置面板切换
function toggleSettings(){
  const row=document.getElementById('apiRow');
  const isVisible=row.style.display!=='none';
  row.style.display=isVisible?'none':'flex';
  document.getElementById('settingsBtn').style.color=isVisible?'#64748b':'#60a5fa';
}
// API key 持久化到 localStorage
const savedKey=localStorage.getItem('ocr_api_key')||'';
if(savedKey)apiKeyInput.value=savedKey;
apiKeyInput.addEventListener('input',()=>{
  localStorage.setItem('ocr_api_key',apiKeyInput.value.trim());
  updateActionBtns();
});
// 历史名称统一为「时间 + 主题」格式
function timeName(topic){const n=new Date(),p=x=>String(x).padStart(2,'0');return p(n.getMonth()+1)+'-'+p(n.getDate())+' '+p(n.getHours())+':'+p(n.getMinutes())+' · '+topic}

// --- 粘贴文本导入 ---
const pasteText=document.getElementById('pasteText'),pasteTopic=document.getElementById('pasteTopic'),
  pasteBtn=document.getElementById('pasteBtn');
pasteBtn.addEventListener('click',submitPaste);
async function submitPaste(){
  const text=pasteText.value.trim();
  if(!text){showToast('请先粘贴文本','#ef4444');return}
  const topic=pasteTopic.value.trim()||text.split('\n')[0].replace(/[#*>`-]/g,'').trim().slice(0,20)||'粘贴文本';
  pasteBtn.disabled=true;pasteBtn.textContent='导入中...';
  try{
    const r=await fetch('/paste',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,topic})});
    const d=await r.json();
    if(!d.success){showToast('导入失败: '+(d.error||'未知错误'),'#ef4444');return}
    rawContent=text;currentTaskId=d.task_id;
    polishedContent='';reportContent='';
    statsBar.innerHTML='';statsBar.style.display='none';
    if(d.download_zip){downloadZipR.href=d.download_zip;downloadZipR.style.display='inline-block'}
    copyBtnR.style.display='inline-block';
    switchTab('raw');
    addHistory(timeName(topic),currentTaskId,rawContent,d.download_zip||'');
    if(apiKeyInput.value.trim()){doPolish();doReport()}
    else{showToast('未设置 API Key，已跳过自动润色与解析','#f59e0b')}
    pasteText.value='';pasteTopic.value='';
  }catch(e){showToast('请求失败: '+e.message,'#ef4444')}
  finally{pasteBtn.disabled=false;pasteBtn.textContent='导入文本'}
}

// mermaid 初始化（暗色主题，手动触发渲染）
if(window.mermaid)mermaid.initialize({startOnLoad:false,theme:'dark',securityLevel:'loose'});
// 页面加载时渲染
renderHistory();

dz.addEventListener('click',()=>fi.click());
dz.addEventListener('dragover',e=>{e.preventDefault();dz.classList.add('drag')});
dz.addEventListener('dragleave',()=>dz.classList.remove('drag'));
dz.addEventListener('drop',e=>{e.preventDefault();dz.classList.remove('drag');handleFile(e.dataTransfer.files[0])});
fi.addEventListener('change',()=>{if(fi.files[0])handleFile(fi.files[0])});

function handleFile(f){
  dz.innerHTML='<p class="main" style="color:#60a5fa">✓ '+f.name+'</p><p style="font-size:.8rem">'+(f.type||'未知类型')+' · '+(f.size/1024).toFixed(1)+' KB</p>';
  btn.disabled=false;
}

function switchTab(tab){
  currentTab=tab;
  document.getElementById('tabRaw').classList.toggle('active',tab==='raw');
  document.getElementById('tabPolished').classList.toggle('active',tab==='polished');
  document.getElementById('tabReport').classList.toggle('active',tab==='report');
  updateActionBtns();
  updateRender();
}

// 刷新按钮：仅在润色/报告页显示；未生成则生成，已生成则重新生成
function updateActionBtns(){
  const ok=rawContent&&apiKeyInput.value.trim()&&(currentTab==='polished'||currentTab==='report');
  refreshBtn.style.display=ok?'inline-block':'none';
  refreshBtn.disabled=(currentTab==='polished'&&polishBusy)||(currentTab==='report'&&reportBusy);
}
function doRefresh(){
  if(currentTab==='polished')doPolish();
  else if(currentTab==='report')doReport();
}

function renderMarkdown(text){
  renderBox.innerHTML=marked.parse(text);
  // 将 mermaid 代码块转为图表渲染
  renderBox.querySelectorAll('pre code.language-mermaid').forEach(code=>{
    const div=document.createElement('div');div.className='mermaid';div.textContent=code.textContent;
    code.parentElement.replaceWith(div);
  });
  if(window.mermaid){try{mermaid.run({nodes:renderBox.querySelectorAll('.mermaid')})}catch(e){}}
}

function updateRender(){
  if(currentTab==='raw'&&rawContent){
    renderMarkdown(rawContent);
  }else if(currentTab==='polished'&&polishedContent){
    renderMarkdown(polishedContent);
  }else if(currentTab==='polished'&&!polishedContent){
    renderBox.innerHTML='<div class="render-placeholder">尚未润色<br><small style="color:#475569">设置 API Key 后自动生成，或点击 🔄 刷新</small></div>';
  }else if(currentTab==='report'&&reportContent){
    renderMarkdown(reportContent);
  }else if(currentTab==='report'&&!reportContent){
    renderBox.innerHTML='<div class="render-placeholder">尚未生成解析<br><small style="color:#475569">设置 API Key 后自动生成，或点击 🔄 刷新</small></div>';
  }else{
    renderBox.innerHTML='<div class="render-placeholder">等待识别结果...</div>';
  }
}

function escapeHtml(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}

function copyCurrent(){
  // 复制当前所在标签页的内容
  copyText(currentTab==='polished'?polishedContent:currentTab==='report'?reportContent:rawContent);
}
function copyText(text){
  if(!text){showToast('没有可复制的内容','#ef4444');return}
  // 优先 Clipboard API，失败则回退 textarea
  if(navigator.clipboard&&navigator.clipboard.writeText){
    navigator.clipboard.writeText(text).then(()=>showToast('已复制到剪贴板')).catch(()=>fallbackCopy(text));
  }else{fallbackCopy(text)}
}
function fallbackCopy(text){
  const ta=document.createElement('textarea');ta.value=text;ta.style.position='fixed';ta.style.left='-9999px';
  document.body.appendChild(ta);ta.select();
  try{document.execCommand('copy');showToast('已复制到剪贴板')}catch(e){showToast('复制失败，请手动选择','#ef4444')}
  document.body.removeChild(ta);
}
function showToast(msg,color='#22c55e'){
  const t=document.createElement('div');t.className='toast';t.textContent=msg;t.style.background=color;
  document.body.appendChild(t);
  setTimeout(()=>{t.classList.add('fade');setTimeout(()=>t.remove(),300)},1500);
}

btn.addEventListener('click',async()=>{
  const f=fi.files[0];if(!f)return;
  loading.style.display='block';statsBar.style.display='none';statsBar.innerHTML='';btn.disabled=true;
  rawContent='';polishedContent='';reportContent='';updateRender();
  const fd=new FormData();const ep=f.type==='application/pdf'?'/ocr/pdf':'/ocr';
  fd.append(ep==='/ocr/pdf'?'pdf':'image',f);fd.append('mode',mode.value);
  const t0=performance.now();
  try{
    // 1. OCR
    const r=await fetch(ep,{method:'POST',body:fd});
    const dtOcr=((performance.now()-t0)/1000).toFixed(2);
    const d=await r.json();
    if(!d.success){showToast('OCR 失败: '+(d.error||'未知错误'),'#ef4444');loading.style.display='none';btn.disabled=false;return}
    rawContent=d.text||'';
    currentTaskId=d.task_id||'';
    if(d.download_zip){downloadZipR.href=d.download_zip;downloadZipR.style.display='inline-block'}
    copyBtnR.style.display='inline-block';
    updateRender();
    // 保存历史
    addHistory(timeName(f.name),currentTaskId,rawContent,d.download_zip||'');

    // 2. GPU 统计（追加而非覆盖，避免抹掉润色/报告的进度）
    fetch('/health').then(r=>r.json()).then(h=>{
      const s=document.createElement('span');
      s.innerHTML='<span class="stats-dot"></span> GPU '+h.vram_used_gb+'/'+h.vram_total_gb+'GB · OCR '+dtOcr+'s';
      statsBar.prepend(s);statsBar.style.display='flex';
    }).catch(()=>{});

    // 3. 自动润色 + 自动生成关键知识点解析（需在 ⚙设置 中填入 API Key）
    if(apiKeyInput.value.trim()){
      doPolish();doReport();
    }else{
      showToast('未设置 API Key，已跳过自动润色与解析','#f59e0b');
    }
  }catch(e){showToast('请求失败: '+e.message,'#ef4444')}
  finally{loading.style.display='none';btn.disabled=false}
});

async function doPolish(){
  const apiKey=apiKeyInput.value.trim();
  if(!apiKey||!rawContent||polishBusy)return;
  polishBusy=true;updateActionBtns();
  statsBar.style.display='flex';
  const tag=document.createElement('span');tag.textContent='⏳ 润色中...';statsBar.appendChild(tag);
  const t0=performance.now();
  try{
    const pr=await fetch('/polish',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:rawContent,api_key:apiKey,task_id:currentTaskId})});
    const pd=await pr.json();
    const dt=((performance.now()-t0)/1000).toFixed(2);
    if(pd.success){
      polishedContent=pd.polished;
      tag.textContent='✨ 润色 '+dt+'s';
      if(currentTab==='raw'||currentTab==='polished')switchTab('polished');
    }else{tag.textContent='⚠ '+(pd.error||'润色失败');tag.style.color='#ef4444'}
  }catch(e){tag.textContent='⚠ 润色请求失败';tag.style.color='#ef4444'}
  polishBusy=false;updateActionBtns();
}

async function doReport(){
  const apiKey=apiKeyInput.value.trim();
  if(!apiKey||!rawContent||reportBusy)return;
  reportBusy=true;updateActionBtns();
  statsBar.style.display='flex';
  const tag=document.createElement('span');tag.textContent='⏳ 解析中...';statsBar.appendChild(tag);
  const t0=performance.now();
  try{
    const pr=await fetch('/report',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:rawContent,api_key:apiKey,task_id:currentTaskId})});
    const pd=await pr.json();
    const dt=((performance.now()-t0)/1000).toFixed(2);
    if(pd.success){
      reportContent=pd.report;
      tag.textContent='📝 解析 '+dt+'s';
      if(currentTab==='report')updateRender();
    }else{tag.textContent='⚠ '+(pd.error||'解析失败');tag.style.color='#ef4444'}
  }catch(e){tag.textContent='⚠ 解析请求失败';tag.style.color='#ef4444'}
  reportBusy=false;updateActionBtns();
}
</script>
</body>
</html>"""


_PREAMBLE_RE = re.compile(r"^(好的|当然|以下是|以下为|请稍等|收到|明白|没问题|我已经|我将|现在)")


def _clean_llm_md(text: str) -> str:
    """清理 LLM 输出：去掉 ``` 整体包裹和开头的客套开场白"""
    t = text.strip()
    # 去掉整体 ```markdown ... ``` 包裹
    if t.startswith("```"):
        lines = t.split("\n")
        if lines[-1].strip() == "```":
            t = "\n".join(lines[1:-1]).strip()
    # 若首个 Markdown 标题前是一段客套开场白（如「好的，请稍等…」），丢弃它
    m = re.search(r"^#{1,6}\s", t, flags=re.M)
    if m and m.start() > 0:
        pre = t[:m.start()].strip()
        if len(pre) <= 300 and _PREAMBLE_RE.match(pre):
            t = t[m.start():].strip()
    return t


@app.route("/", methods=["GET"])
def home():
    """Web 界面"""
    return render_template_string(HOME_HTML)


@app.route("/health", methods=["GET"])
def health():
    """健康检查"""
    return jsonify({
        "status": "ok",
        "device": DEVICE,
        "vram_used_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
    })


@app.route("/ocr", methods=["POST"])
def ocr_image():
    """
    OCR 单张图片

    请求: POST multipart/form-data
      - image: 图片文件（jpg/png等）
      - mode: (可选) 'gundam' 或 'base', 默认 'gundam'

    返回: JSON { "success": true, "text": "...", "output_path": "..." }
    """
    if "image" not in request.files:
        return jsonify({"success": False, "error": "缺少 image 文件"}), 400

    file = request.files["image"]
    mode = request.form.get("mode", "gundam")

    # 保存临时文件
    suffix = Path(file.filename).suffix if file.filename else ".png"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        file.save(tmp.name)
        image_path = tmp.name

    try:
        task_id = Path(image_path).stem + "_" + os.urandom(4).hex()
        output_dir = str(OUTPUT_BASE / task_id)

        # 调用模型推理
        model.infer(
            tokenizer,
            prompt="<image>document parsing.",
            image_file=image_path,
            output_path=output_dir,
            base_size=1024,
            image_size=640 if mode == "gundam" else 1024,
            crop_mode=(mode == "gundam"),
            max_length=32768,
            no_repeat_ngram_size=35,
            ngram_window=128,
            save_results=True,
        )

        # 读取输出结果（.md 文件）
        result_text = ""
        result_md = ""
        result_img = ""
        for f in sorted(Path(output_dir).iterdir()):
            if f.suffix == ".md":
                result_md = str(f)
                result_text = f.read_text(encoding="utf-8")
            elif f.suffix in (".jpg", ".png"):
                result_img = str(f)

        return jsonify({
            "success": True,
            "text": result_text.strip(),
            "task_id": task_id,
            "download_zip": f"/download/{task_id}/result.zip",
            "mode": mode,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

    finally:
        # 清理临时图片
        try:
            os.unlink(image_path)
        except OSError:
            pass


@app.route("/ocr/pdf", methods=["POST"])
def ocr_pdf():
    """
    OCR PDF 文档（转图片后逐页识别）

    请求: POST multipart/form-data
      - pdf: PDF 文件
      - dpi: (可选) 渲染 DPI, 默认 200

    返回: JSON { "success": true, "pages": [...], "text": "..." }
    """
    if "pdf" not in request.files:
        return jsonify({"success": False, "error": "缺少 pdf 文件"}), 400

    file = request.files["pdf"]
    dpi = int(request.form.get("dpi", 200))

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        file.save(tmp.name)
        pdf_path = tmp.name

    try:
        task_id = Path(pdf_path).stem + "_" + os.urandom(4).hex()
        output_dir = str(OUTPUT_BASE / task_id)

        # PDF 转图片
        doc = fitz.open(pdf_path)
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        image_paths = []

        tmp_img_dir = tempfile.mkdtemp(prefix="pdf_pages_")
        for i, page in enumerate(doc):
            out_path = os.path.join(tmp_img_dir, f"page_{i+1:04d}.png")
            page.get_pixmap(matrix=mat).save(out_path)
            image_paths.append(out_path)
        doc.close()

        # 多页推理
        model.infer_multi(
            tokenizer,
            prompt="<image>Multi page parsing.",
            image_files=image_paths,
            output_path=output_dir,
            image_size=1024,
            max_length=32768,
            no_repeat_ngram_size=35,
            ngram_window=1024,
            save_results=True,
        )

        # 收集结果（.md 文件）
        pages_text = {}
        download_files = []
        for f in sorted(Path(output_dir).iterdir()):
            if f.suffix == ".md":
                pages_text[f.stem] = f.read_text(encoding="utf-8")
                download_files.append(f"/download/{task_id}/{f.name}")
            elif f.suffix in (".jpg", ".png"):
                download_files.append(f"/download/{task_id}/{f.name}")

        full_text = "\n\n".join(pages_text.values())

        return jsonify({
            "success": True,
            "pages": pages_text,
            "text": full_text,
            "task_id": task_id,
            "download_zip": f"/download/{task_id}/result.zip",
            "dpi": dpi,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

    finally:
        try:
            os.unlink(pdf_path)
        except OSError:
            pass


@app.route("/paste", methods=["POST"])
def paste_text():
    """
    导入用户粘贴的文本（不经 OCR），创建任务目录以便润色/解析结果持久化

    请求: POST JSON { "text": "...", "topic": "(可选) 主题" }
    返回: JSON { "success": true, "task_id": "...", "download_zip": "..." }
    """
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"success": False, "error": "文本为空"}), 400

    topic = (data.get("topic") or "").strip() or "粘贴文本"
    safe = re.sub(r"[^\w一-鿿-]+", "_", topic)[:40] or "paste"
    task_id = safe + "_" + os.urandom(4).hex()
    task_dir = OUTPUT_BASE / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "result.md").write_text(text, encoding="utf-8")

    return jsonify({
        "success": True,
        "task_id": task_id,
        "download_zip": f"/download/{task_id}/result.zip",
    })


@app.route("/polish", methods=["POST"])
def polish_text():
    """
    用大模型润色 OCR 结果

    请求: POST JSON
      { "text": "...", "api_key": "sk-xxx", "api_url": "https://api.deepseek.com/v1/chat/completions", "model": "deepseek-chat" }

    返回: JSON { "success": true, "polished": "..." }
    """
    data = request.get_json(force=True)
    raw_text = (data.get("text") or "").strip()
    if not raw_text:
        return jsonify({"success": False, "error": "文本为空"}), 400

    api_key = (data.get("api_key") or "").strip()
    if not api_key:
        return jsonify({"success": False, "error": "未提供 API Key"}), 400

    api_url = data.get("api_url", "https://api.deepseek.com/v1/chat/completions").strip()
    model_name = data.get("model", "deepseek-chat").strip()
    task_id = (data.get("task_id") or "").strip()

    prompt = f"""请将以下 OCR 识别结果整理为排版良好的 Markdown 文档：

1. 修正 OCR 可能产生的错别字、标点错误
2. 如果是表格数据，用 Markdown 表格呈现
3. 如果是发票/账单，整理为结构化格式
4. 如果是普通文档段落，优化排版使其阅读更流畅
5. 保持原始信息完整，不要添加虚构内容

原始 OCR 文本：
---
{raw_text}
---

请直接输出润色后的纯 Markdown 文本，不要加任何解释说明或前缀。"""

    try:
        resp = requests.post(
            api_url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "你是一个专业的文档排版助手。你的任务是将 OCR 识别后的原始文本整理为结构清晰、格式规范的 Markdown 文档。你必须直接输出纯 Markdown 格式的内容，不要加任何解释说明或前缀。"},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.3,
                "max_tokens": 4096,
            },
            timeout=60,
        )
        resp.raise_for_status()
        result = resp.json()
        polished = _clean_llm_md(result["choices"][0]["message"]["content"])

        # 保存润色结果到输出目录
        if task_id:
            task_dir = OUTPUT_BASE / task_id
            if task_dir.exists():
                (task_dir / "polished.md").write_text(polished, encoding="utf-8")

        return jsonify({"success": True, "polished": polished})
    except requests.exceptions.Timeout:
        return jsonify({"success": False, "error": "润色超时，请重试"}), 504
    except requests.exceptions.HTTPError as e:
        detail = ""
        try:
            detail = e.response.json()
        except Exception:
            detail = e.response.text
        return jsonify({"success": False, "error": f"API 错误: {detail}"}), 502
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/text/<task_id>", methods=["GET"])
def get_text(task_id):
    """获取任务的完整 OCR 文本（用于历史记录回看）"""
    task_dir = OUTPUT_BASE / task_id
    if not task_dir.exists():
        return jsonify({"success": False, "error": "任务不存在"}), 404
    texts = {}
    for f in sorted(task_dir.iterdir()):
        if f.suffix == ".md":
            texts[f.name] = f.read_text(encoding="utf-8")
    return jsonify({"success": True, "texts": texts})


@app.route("/report", methods=["POST"])
def report_text():
    """
    基于 OCR 结果生成完整知识点报告

    请求: POST JSON
      { "text": "...", "api_key": "sk-xxx", "task_id": "(可选)" }

    返回: JSON { "success": true, "report": "..." }
    """
    data = request.get_json(force=True)
    raw_text = (data.get("text") or "").strip()
    if not raw_text:
        return jsonify({"success": False, "error": "文本为空"}), 400

    api_key = (data.get("api_key") or "").strip()
    if not api_key:
        return jsonify({"success": False, "error": "未提供 API Key"}), 400

    api_url = data.get("api_url", "https://api.deepseek.com/v1/chat/completions").strip()
    model_name = data.get("model", "deepseek-chat").strip()
    task_id = (data.get("task_id") or "").strip()

    prompt = f"""请先通读以下文本，完成两步准备：提炼文中的关键词与核心概念，并据此判断这段文字所属的科研领域。

然后进入角色：你是一位精通该领域的资深专家，面前是一位初次接触该领域的学者，他对这段文字并不是很理解。请你以教材的写法，由浅入深、娓娓道来地讲解这段内容，用通俗的语言让他真正理解，同时表述尽可能保持学术规范。

写作结构：
1. 开篇一小节：点明这段文字属于什么科研领域，列出提炼到的关键词（加粗），并用两三句话概述全文主旨
2. 主体讲解：按认知顺序组织——先铺垫理解所需的背景概念，再逐层深入到文中的具体内容、方法与细节；每引入一个关键概念，先给出准确定义，再用通俗的语言或恰当的类比解释
3. 结尾一小节：串联各知识点，帮助学者形成整体图景

写作要求：
- 通俗与学术并重：解释用大白话讲透，但术语、定义、表述保持学术严谨
- 忠于原文：不虚构原文没有的事实；可补充该领域公认的背景知识以辅助理解，并明确其为背景补充
- 适当使用 Markdown 语法（层级标题、加粗、列表、表格、引用块）让层次清晰易读

原始文本：
---
{raw_text}
---

输出规则（必须遵守）：输出的第一行必须是 Markdown 标题（# 开头）；严禁输出「好的」「请稍等」「我已经通读」等任何开场白、过渡语或结尾说明，直接给出讲解文稿正文。"""

    try:
        resp = requests.post(
            api_url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "你是一位精通多领域的资深学者与教材作者，擅长把艰深的专业内容讲给初学者听。你的讲解由浅入深、娓娓道来：先判断文本所属领域并提炼关键词，再以领域专家的身份，用通俗但学术规范的语言逐层展开讲解。使用 Markdown 格式输出，直接输出讲解内容，不要加任何前缀或解释。"},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.3,
                "max_tokens": 8192,
            },
            timeout=120,
        )
        resp.raise_for_status()
        result = resp.json()
        report = _clean_llm_md(result["choices"][0]["message"]["content"])

        # 保存报告到输出目录
        if task_id:
            task_dir = OUTPUT_BASE / task_id
            if task_dir.exists():
                (task_dir / "report.md").write_text(report, encoding="utf-8")

        return jsonify({"success": True, "report": report})
    except requests.exceptions.Timeout:
        return jsonify({"success": False, "error": "解析超时，请重试"}), 504
    except requests.exceptions.HTTPError as e:
        detail = ""
        try:
            detail = e.response.json()
        except Exception:
            detail = e.response.text
        return jsonify({"success": False, "error": f"API 错误: {detail}"}), 502
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/download/<task_id>/<filename>")
def download_file(task_id, filename):
    """下载识别结果文件"""
    task_dir = OUTPUT_BASE / task_id
    fpath = task_dir / filename
    if not fpath.exists():
        if filename == "result.zip":
            return _make_zip(task_dir, task_id)
        return jsonify({"success": False, "error": "文件不存在"}), 404
    return send_file(str(fpath), as_attachment=True)


def _make_zip(task_dir, task_id):
    """打包所有结果文件为 zip"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(task_dir.iterdir()):
            if f.is_file() and f.suffix in ('.md', '.jpg', '.png'):
                zf.write(f, f.name)
            elif f.is_dir():
                for sf in sorted(f.iterdir()):
                    if sf.is_file() and sf.suffix in ('.md', '.jpg', '.png'):
                        zf.write(sf, f"assets/{f.name}/{sf.name}")
    buf.seek(0)
    return send_file(buf, mimetype='application/zip', as_attachment=True,
                     download_name=f"ocr_{task_id}.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unlimited OCR API Server")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--model", default="baidu/Unlimited-OCR", help="模型名称或路径")
    parser.add_argument("--device", default="cuda", help="设备: cuda / cpu")
    args = parser.parse_args()

    DEVICE = args.device

    # 加载模型
    print("=" * 60)
    print("  Baidu Unlimited OCR — 本地 API 服务")
    print("=" * 60)
    load_model(args.model)

    print(f"\n[INFO] 服务启动: http://{args.host}:{args.port}")
    print(f"[INFO] 健康检查: http://{args.host}:{args.port}/health")
    print(f"[INFO] OCR 接口: POST http://{args.host}:{args.port}/ocr")
    print(f"[INFO] PDF 接口: POST http://{args.host}:{args.port}/ocr/pdf")
    print("-" * 60)

    app.run(host=args.host, port=args.port, debug=False)
