"""Original synthetic test tones only; NOT samples of a real musical instrument."""
from pathlib import Path
import math, wave, struct

## @brief Generate.
# @param path Filesystem path.
# @param rate Sample rate or rate parameter.
# @return Result of generate.
def generate(path:Path, rate=48000):
    path.mkdir(parents=True,exist_ok=True)
    roots=[('demo_C3.wav',48,36,59),('demo_C5.wav',72,60,83),('demo_C6.wav',84,84,96)]
    with (path/'zones.tsv').open('w',newline='\n') as f:
        f.write('min_midi\tmax_midi\troot_midi\twav\trelease_ms\tloop_start\tloop_end\n')
        for name,midi,low,hi in roots:
            f.write(f'{low}\t{hi}\t{midi}\t{name}\t30\t24000\t72000\n')
            fundamental=440*2**((midi-69)/12)
            with wave.open(str(path/name),'wb') as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(rate)
                values=[]
                for i in range(rate*3):
                    t=i/rate
                    v=0.17*(math.sin(2*math.pi*fundamental*t)+0.26*math.sin(2*math.pi*2*fundamental*t)+0.11*math.sin(2*math.pi*3*fundamental*t))
                    values.append(int(max(-32768,min(32767,round(v*32767)))))
                w.writeframes(struct.pack('<'+'h'*len(values),*values))
    return path
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(generate(a.out))
