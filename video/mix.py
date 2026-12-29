"""Mix the generated Sound stems locally. No external Python packages."""
from pathlib import Path
import subprocess

score='audio/music-45s-e9ca41105ff1.wav'
voice='audio/music-45s-4b4cc1d4a4d3.wav'
latch='audio/music-1.5s-857c8be2e8a9.wav'
# Mechanical seat times in the seven-second shot.
seats=[.64+3.44*.965,1.23+3.24*.965,1.55+3.24*.965,1.28+3.83*.965,1.45+4.13*.965]
def run(*args):
    subprocess.run(['ffmpeg','-v','error','-y',*args],check=True)
def mix(short):
    duration=7 if short else 45
    if short:
        chain=['[0:a]atrim=6:13,asetpts=PTS-STARTPTS,volume=2dB,afade=t=in:d=0.2,afade=t=out:st=6.2:d=0.8[bed]']
        streams=['[bed]']
    else:
        chain=["[0:a]volume='if(lt(t,30.25),0.58,if(lt(t,31),0.58*(31-t)/0.75,if(lt(t,34.7),0,0.83*min(1,(t-34.7)/0.6))))':eval=frame,afade=t=out:st=43.9:d=1.1[bed]",
               '[2:a]highpass=f=75,volume=18dB,acompressor=threshold=0.24:ratio=2.4:attack=6:release=95:makeup=1.36[vo]']
        streams=['[bed]','[vo]']
    hits=seats if short else [7+(s-2.05)/.45 for s in seats]+[27.52,27.86,28.23,28.54,28.91,36.88]
    chain.append('[1:a]asplit='+str(len(hits))+''.join(f'[s{i}]' for i in range(len(hits))))
    for i,at in enumerate(hits):
        rate=[1,1.17,1.09,.92,.82][i%5]
        delay=round((at-.237/rate)*1000)
        level=-6 if short or i==10 else -14 if i>=5 else -10
        chain.append(f'[s{i}]asetrate={round(rate*48000)},aresample=48000,volume={level}dB,adelay={delay}:all=1[h{i}]')
        streams.append(f'[h{i}]')
    chain.append(''.join(streams)+f'amix=inputs={len(streams)}:normalize=0:duration=first,alimiter=limit=0.81:level=0:latency=1,atrim=duration={duration}[out]')
    out='build/short.wav' if short else 'build/intro.wav'
    run('-i',score,'-i',latch,'-i',voice,'-filter_complex',';'.join(chain),'-map','[out]',out)
mix(True)
mix(False)
run("-i","build/short.wav","-c:a","libmp3lame","-q:a","2","preview/assembly.mp3")
run('-i','build/short.wav','-c:a','aac','-b:a','192k','preview/assembly.m4a')
run('-i','preview/assembly.mp4','-i','preview/assembly.m4a','-map','0:v','-map','1:a','-c','copy','-movflags','+faststart','preview/assembly-sound.mp4')
Path("preview/assembly.mp4").write_bytes(Path("preview/assembly-sound.mp4").read_bytes())
