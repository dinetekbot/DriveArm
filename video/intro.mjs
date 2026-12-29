import {chromium} from 'playwright-core'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'


import {setTimeout as sleep} from 'node:timers/promises'
const [name,start,end]=process.argv.slice(2),test=name==='review'
const browser=await chromium.launch({executablePath:process.env.CHROMIUM||'/usr/lib64/chromium-browser/chromium-browser',chromiumSandbox:true,args:['--use-gl=angle','--use-angle=swiftshader','--disable-dev-shm-usage']})
try{
 const page=await browser.newPage()
 page.on('pageerror',e=>console.error(e.message))
 await page.route('**/*',route=>{
   const u=new URL(route.request().url()),p=u.pathname.slice(1)
   if(u.host!=='studio.local'||p.includes('..')||!p.match(/^[\w./-]+\.(js|html)$/))return route.abort()
   return route.fulfill({body:readFileSync(p),contentType:p.endsWith('.js')?'application/javascript':'text/html'})
 })
 await page.goto('http://studio.local/index.html?intro&w='+(test?640:1920))
 await page.waitForFunction(()=>!!window.draw)
 async function shot(t){
   return Buffer.from(await page.evaluate(t=>{draw(t);return document.querySelector('canvas').toDataURL('image/jpeg',.95).split(',')[1]},t),'base64')
 }
 if(test) {
   for(const s of process.argv.slice(3))writeFileSync('build/t'+s+'.jpg',await shot(+s))
 }else{
 const temp='/sys/class/hwmon/hwmon5/temp1_input'
 for(let i=Math.round(+start*30);i<Math.round(+end*30);i++){
   const file='build/frames/'+String(i).padStart(4,'0')+'.jpg'
   if(existsSync(file))continue
   if(i%10===0 && existsSync(temp))while(+readFileSync(temp)>87000)await sleep(3000)
   writeFileSync(file,await shot(i/30))
   if(i%60===0)console.log('Second',i/30,new Date().toISOString())
 }
}}finally{await browser.close()}
