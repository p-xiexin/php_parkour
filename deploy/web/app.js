import * as THREE from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';
const $=id=>document.getElementById(id), fmt=(v,n=1)=>v==null?'—':Number(v).toFixed(n);
let latest=null, lastReceive=0, bodies=[], sceneReady=false;
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));$('scene').appendChild(renderer.domElement);
const scene=new THREE.Scene();scene.background=new THREE.Color('#141b24');
const camera=new THREE.PerspectiveCamera(45,1,.1,200);camera.up.set(0,0,1);
const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=true;orbit.minDistance=.5;orbit.maxDistance=100;
scene.add(new THREE.HemisphereLight(0xddeeff,0x647080,2));const light=new THREE.DirectionalLight(0xffffff,2.5);light.position.set(3,-4,6);scene.add(light);
const grid=new THREE.GridHelper(40,80,0x75869a,0x3b4b60);grid.rotation.x=Math.PI/2;grid.position.z=.01;grid.material.depthWrite=false;scene.add(grid);
const floor=new THREE.Mesh(new THREE.PlaneGeometry(160,160),new THREE.MeshBasicMaterial({color:0x202a36,side:THREE.DoubleSide}));floor.position.z=-.002;scene.add(floor);
let followReady=false, followYaw=0, followTime=0;
const smoothTarget=new THREE.Vector3();
function reset(){followReady=false;const p=latest?.robot.world_position||[0,0,1];camera.position.set(p[0]-3.5,p[1],p[2]+1.3);orbit.target.fromArray(p);orbit.update()}
$('reset').onclick=reset;reset();
new ResizeObserver(()=>{const e=$('scene');renderer.setSize(e.clientWidth,e.clientHeight);camera.aspect=e.clientWidth/e.clientHeight;camera.updateProjectionMatrix()}).observe($('scene'));
let poseFrames=[], poseStamp=null, poseError=null;
const blendPosition=new THREE.Vector3(), blendQuaternion=new THREE.Quaternion();
function animate(t){requestAnimationFrame(animate);interpolatePose(t);orbit.update();renderer.render(scene,camera)}
requestAnimationFrame(animate);
async function loadScene(){const response=await fetch('/api/scene');if(!response.ok)throw Error('无法加载机器人模型');const spec=await response.json();grid.visible=spec.source==='sim';const terrainGround=spec.geometry.some(g=>g.body===0&&g.type==='box'&&g.size[0]>10&&g.size[1]>10);floor.visible=spec.source==='sim'&&!terrainGround;bodies=Array.from({length:spec.bodies},()=>{const b=new THREE.Group();b.visible=false;scene.add(b);return b});for(const item of spec.geometry){let geo;
 if(item.type==='mesh'){geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(item.vertices.flat(),3));geo.setIndex(item.faces.flat());geo.computeVertexNormals()}
 else if(item.type==='box')geo=new THREE.BoxGeometry(...item.size.map(v=>v*2));
 else if(item.type==='sphere')geo=new THREE.SphereGeometry(item.size[0],16,12);
 else if(item.type==='plane')continue;
 const mesh=new THREE.Mesh(geo,new THREE.MeshStandardMaterial({color:new THREE.Color(...item.color.slice(0,3)),roughness:.7}));mesh.position.fromArray(item.position);const [w,x,y,z]=item.quaternion;mesh.quaternion.set(x,y,z,w);bodies[item.body].add(mesh);
 }sceneReady=true;reset();}
let oldPosition=null;
const forward=new THREE.Vector3(), desiredCamera=new THREE.Vector3();
function followPosition(p){
 const following=$('follow').checked;
 const now=performance.now(), dt=Math.min(.1,Math.max(0,(now-followTime)/1000));followTime=now;
 if(!following)followReady=false;
 orbit.enableRotate=orbit.enablePan=!following;
 if(following){
  forward.set(1,0,0).applyQuaternion(bodies[1].quaternion);forward.z=0;
  if(forward.lengthSq()>1e-6)forward.normalize();else forward.set(1,0,0);
  const yaw=Math.atan2(forward.y,forward.x);
  if(!followReady||(oldPosition&&p.distanceTo(oldPosition)>2)){
   smoothTarget.copy(p);followYaw=yaw;followReady=true;
  }else{
   // Frame-rate independent filters: soften body bob and heading oscillations.
   smoothTarget.lerp(p,1-Math.exp(-dt/.18));
   const delta=Math.atan2(Math.sin(yaw-followYaw),Math.cos(yaw-followYaw));
   followYaw+=delta*(1-Math.exp(-dt/.25));
  }
  forward.set(Math.cos(followYaw),Math.sin(followYaw),0);
  const distance=THREE.MathUtils.clamp(orbit.getDistance(),1,30);
  desiredCamera.copy(smoothTarget).addScaledVector(forward,-distance/Math.sqrt(1+.35*.35));
  desiredCamera.z=smoothTarget.z+distance*.35/Math.sqrt(1+.35*.35);
  camera.position.copy(desiredCamera);orbit.target.copy(smoothTarget);
 }
 oldPosition=p.clone();grid.position.x=Math.round(p.x);grid.position.y=Math.round(p.y);floor.position.x=p.x;floor.position.y=p.y;
}
function interpolatePose(t){
 if(!sceneReady||!poseFrames.length)return;
 const target=t-80;while(poseFrames.length>2&&poseFrames[1].received<target)poseFrames.shift();
 const a=poseFrames[0],b=poseFrames[1]||a;
 const fraction=b===a?1:THREE.MathUtils.clamp((target-a.received)/(b.received-a.received),0,1);
 bodies.forEach((body,i)=>{body.visible=true;body.position.fromArray(a.bodies.position[i]).lerp(blendPosition.fromArray(b.bodies.position[i]),fraction);const qa=a.bodies.quaternion[i],qb=b.bodies.quaternion[i];body.quaternion.set(qa[1],qa[2],qa[3],qa[0]).slerp(blendQuaternion.set(qb[1],qb[2],qb[3],qb[0]),fraction)});
 followPosition(new THREE.Vector3(...a.position).lerp(blendPosition.fromArray(b.position),fraction));
}
async function pollPose(){
 try{const r=await fetch('/api/pose',{cache:'no-store'});if(!r.ok)throw Error(`姿态 HTTP ${r.status}`);const s=await r.json();if(s&&s.stamp!==poseStamp){poseStamp=s.stamp;poseError=null;s.received=performance.now();poseFrames.push(s);if(poseFrames.length>8)poseFrames.shift()}}
 catch(e){poseError=String(e)}finally{setTimeout(pollPose,20)}
}
pollPose();
function metric(name,value){return `<div class="metric">${name}<b>${value}</b></div>`}
function drawDepth(d){if(!d)return;const c=$('depth').getContext('2d');const image=c.createImageData(87,58);d.flat().forEach((v,i)=>{const b=Math.max(0,Math.min(255,(3-v)/2.7*255));image.data.set([b,b,b,255],i*4)});c.putImageData(image,0,0)}
function render(s){latest=s;const j=s.joints,streams=s.streams;
 $('sim-controls').hidden=s.source!=='sim';
 const rig=s.world?.harness;
 $('harness-state').textContent=rig?`吊架高度 ${fmt(rig.height,2)} m · 支撑 ${fmt(rig.force_n,0)} N`:'吊架状态未知';
 document.querySelectorAll('[data-action]').forEach(b=>b.disabled=streams.world.status!=='live');
 const pos=s.robot.world_position,angles=s.robot.rpy_deg;$('anchor-note').hidden=pos!==null;
 $('source').textContent=s.source==='sim'?'仿真':'真机';
 $('metrics').innerHTML=metric('机器人状态',`${fmt(streams.state.hz)} Hz / ${fmt(streams.state.age_ms,0)} ms`)+metric('控制指令',`${fmt(streams.command.hz)} Hz / ${fmt(streams.command.age_ms,0)} ms`)+metric('深度',`${fmt(streams.depth.hz)} Hz / ${fmt(streams.depth.age_ms,0)} ms`);
 const pixels=s.depth.pixels;drawDepth(pixels);$('depth').style.opacity=streams.depth.status==='live'?'1':'.35';
}
$('depth').onmousemove=e=>{if(!latest?.depth.pixels)return;const r=e.target.getBoundingClientRect(),x=Math.min(86,Math.floor((e.clientX-r.left)/r.width*87)),y=Math.min(57,Math.floor((e.clientY-r.top)/r.height*58));$('pixel').textContent=`像素 (${x}, ${y}) · ${fmt(latest.depth.pixels[y][x],3)} m`};
let networkError='', receivedStamp=null;async function poll(){try{const r=await fetch('/api/state',{cache:'no-store'});if(!r.ok)throw Error(`HTTP ${r.status}`);const s=await r.json();if(s&&s.stamp!==receivedStamp){receivedStamp=s.stamp;lastReceive=performance.now();networkError='';render(s)}}catch(e){networkError=String(e)}finally{setTimeout(poll,200)}}
setInterval(()=>{
 const stale=!lastReceive||performance.now()-lastReceive>1000;
 $('connection').textContent=stale?'连接中断':'实时连接';
 $('connection').className=`badge ${stale?'bad':'good'}`;
},250);
loadScene().catch(e=>{$('scene').append(document.createTextNode('三维模型加载失败：'+e));console.error(e)});poll();

document.querySelectorAll('[data-action]').forEach(button=>button.onclick=async()=>{
 button.disabled=true;
 try{
  const r=await fetch('/api/sim',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:button.dataset.action})});
  const result=await r.json();if(!r.ok||!result.ok)throw Error(result.error||'控制失败');
  $('sim-result').textContent=button.dataset.action==='reset'?'已重置 · 仿真拒收旧指令，请先锁定再接管':'已执行';
  if(button.dataset.action==='reset'){poseFrames=[];oldPosition=null;}
 }catch(error){$('sim-result').textContent=String(error)}finally{button.disabled=false}
});
