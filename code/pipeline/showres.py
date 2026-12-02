import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    if r["status"] != "sig":
        print(r); continue
    print(r["tic"], r["iter"], "P=%.5f t0=%.4f dur=%.3f dep=%.0fppm sde=%.1f snrp=%.1f ntr=%d dom=%.2f oe=%.1f sec=%.1f any=%.1f sml=%.0f lag=%.0f cen=%.3f/%.1f f12=%s rp=%.1f nper=%d rt=%s" % (r["P"], r["t0"], r["dur"], r["depth"]*1e6, r["sde"], r["snr_pink"], r["ntr"], r["single_dom"], r["oe_sig"], r["sec_sig"], r["any_sig"], (r["d_sml"] or 0)*1e6, (r["d_lag"] or 0)*1e6, r["cen_shift_px"], r["cen_sig"], r.get("tr_f12"), r["rp_re"], r["nper"], r.get("runtime")))
