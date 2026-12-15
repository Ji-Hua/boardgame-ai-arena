"""Name, SHA-256, architecture and parameter count of the side-experiment weight files (run inside the old platform image)."""
import glob, hashlib, json, os, torch
out = []
for f in sorted(glob.glob('/in/bignet/models/*.pt') + glob.glob('/in/capacity/*.pt')):
    b = open(f, 'rb').read(); d = torch.load(f, map_location='cpu', weights_only=True); s = d.get('state', d)
    skip = ('running_mean', 'running_var', 'num_batches_tracked')
    out.append(dict(file=os.path.relpath(f, '/in'), sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), arch=d.get('arch') if 'state' in d else None,
                    config=d.get("cfg") if "state" in d else None, epoch=d.get("epoch") if "state" in d else None, parameters=sum(v.numel() for k, v in s.items() if not k.endswith(skip)), modified=os.path.getmtime(f)))
json.dump(out, open('/out/side-weights.json', 'w'), indent=1); print(len(out), 'weight files')
