"""Retain only simple closed building ways for the Zurich and buffers."""
import osmium,sys,json,gzip
src=sys.argv[1]
print(osmium.io.Reader(src).header().get('osmosis_replication_timestamp'),flush=True)
class Map(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.out=[]
    def way(self,w):
        if 'building' not in w.tags or w.tags['building']=='no' or not w.is_closed() or len(w.nodes)<4: return
        try:
            p=w.nodes[0].location
            if not 8.530<p.lon<8.56 or not (47.373<p.lat<47.397):return
            self.out.append([w.id,w.tags.get("height"),w.tags.get("building:levels"),[[n.lon,n.lat] for n in w.nodes]])
        except osmium.InvalidLocationError: pass
m=Map();m.apply_file(src,locations=True,idx="flex_mem")
print(len(m.out))
with gzip.open("data/zurich_buildings.json.gz","wt") as f:json.dump(m.out,f,separators=(',',':'))

