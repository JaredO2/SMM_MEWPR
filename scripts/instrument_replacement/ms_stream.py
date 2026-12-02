import math
## @brief Consume serialized official stream; pair by ID, not pitch or ordering.
# @param stream Stream.
# @param duration Duration of the relevant input or event.
# @param expected_chunks Expected chunks.
# @param progress Progress.
# @return Tuple containing the resulting values.
def decode_stream(stream,duration,expected_chunks,progress=None):
 """Consume serialized official stream; pair by ID, not pitch or ordering."""
 opened={};seen=set();es=[];excluded=[];last=-1
 for r in stream:
  typ=r['type']
  if typ=='progress':
   n=int(r['completed']);total=int(r['total'])
   if total!=expected_chunks or not 0<=n<=total or n<last:raise ValueError('invalid chunk progress')
   last=n
   if progress:progress(n,total)
  elif typ=='start':
   i=int(r['index']);m=int(r['pitch']);s=float(r['start_time']);inst=str(r['instrument'])
   if i in seen or not 0<=m<=127 or not math.isfinite(s) or s<0:raise ValueError('invalid start')
   seen.add(i);opened[i]=dict(id=i,midi=m,start=s,instrument=inst)
  elif typ=='end':
   i=int(r['start_event_index']);e=float(r['end_time']);x=opened.pop(i)
   if not math.isfinite(e):raise ValueError('nonfinite end')
   x['raw_end']=e
   if e<x['start']:
    excluded.append(dict(x,reason='reversed_interval',completed_chunks=last));continue
   if x['instrument']=='drums':excluded.append(dict(x,reason='unpitched_drum'));continue
   if x['start']>=duration:excluded.append(dict(x,reason='outside_excerpt'));continue
   if e<=x['start']:excluded.append(dict(x,reason='zero_duration'));continue
   if e>duration:excluded.append(dict(x,reason='offset_clipped_at_excerpt'))
   es.append(dict(x,end=min(e,duration),mean=None))
  else:raise ValueError('unknown stream event')
 if opened or last!=expected_chunks:raise ValueError('incomplete event stream')
 return sorted(es,key=lambda x:(x['start'],x['midi'],x['end'],x['id'])),excluded

## @brief Handle event dict.
# @param x Input value or array.
# @return Mapping containing the computed records.
def event_dict(x):
 from muscriptor.events import NoteStartEvent,NoteEndEvent,ProgressEvent
 if isinstance(x,NoteStartEvent):return dict(type='start',index=int(x.index),pitch=int(x.pitch),start_time=float(x.start_time),instrument=x.instrument)
 if isinstance(x,NoteEndEvent):return dict(type='end',start_event_index=int(x.start_event_index),end_time=float(x.end_time))
 if isinstance(x,ProgressEvent):return dict(type='progress',completed=int(x.completed),total=int(x.total))
 raise TypeError(type(x))
