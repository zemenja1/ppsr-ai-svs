"""Generate a COMSOL batch class that runs cases of the Application Library model capacitor_ac.mph
(ACDC_Module/Devices,_Capacitive/capacitor_ac: disc capacitor with a quartz-glass dielectric in air, 3D, frequency
domain, length unit cm). Usage:

    python gen_capacitor.py <Class> <cases.json>
    comsolbatch -inputfile <Class>.class -nosave > <Class>.out

Case kinds (all with the frequency list of the case):
  U  uniform dielectric: eps_r, sigma
  D  Debye dielectric:   eps_r = einf + de / (1 + j*omega*tau), sigma
  L  two layers:         lower layer (thickness d1 in cm, eps1, sig1) + upper layer (eps2, sig2), total gap 3 cm
  V  void:               coin-shaped void (radius rv, height hv, in cm) on the axis in the middle of the glass, eps=1
Selections are made by coordinates (ball selections), so they survive the geometry changes of kinds L and V.
Output lines:  GY,<cid>,freq,Re Y,Im Y | LQ,<cid>,freq,P_glass | AV,<cid>,freq,<|E| averages> | MX,<cid>,freq,<|E| max>
CAP_MPH: path of capacitor_ac.mph. COMSOLCOMPILE: path of comsolcompile.
"""
import os, sys, json, subprocess
MPH = os.environ.get("CAP_MPH", "capacitor_ac.mph").replace(chr(92), "/")
TEMPLATE = r'''
import com.comsol.model.*;
import com.comsol.model.util.*;
public class %(cls)s {
  static void out(String s) { System.out.println(s); System.out.flush(); }
  static void dump(Model m, String num, String tab, String key, String cid) {
    m.result().table(tab).clearTableData();
    m.result().numerical(num).setResult();
    double[][] d = m.result().table(tab).getReal();
    for (double[] r : d) { StringBuilder sb = new StringBuilder(key + "," + cid); for (double v : r) sb.append(",").append((float) v); out(sb.toString()); }
  }
  static void ball(ModelNode c, String tag, double z) {
    try { c.selection().remove(tag); } catch (Exception e) {}
    c.selection().create(tag, "Ball");
    c.selection(tag).set("entitydim", "3");
    c.selection(tag).set("posx", "0"); c.selection(tag).set("posy", "0"); c.selection(tag).set("posz", "" + z);
    c.selection(tag).set("r", "1e-3"); c.selection(tag).set("condition", "intersects");
  }
  static void union(ModelNode c, String tag, String[] in) {
    try { c.selection().remove(tag); } catch (Exception e) {}
    c.selection().create(tag, "Union"); c.selection(tag).set("entitydim", "3"); c.selection(tag).set("input", in);
  }
  static String[] iso(String v) { return new String[]{v, "0", "0", "0", v, "0", "0", "0", v}; }
  public static void main(String[] a) {
    String[][] cases = %(cases)s;
    for (String[] k : cases) {
      out("CASE," + String.join(";", k));
      try {
        Model m = ModelUtil.load("cap", "%(mph)s");
        ModelNode c = m.component("comp1");
        String kind = k[1];
        // geometry changes (length unit cm): glass from z = 8.5 to 11.5, electrodes r = 10
        double zLow = 10.0, zUp = 10.0;
        if (kind.equals("L")) {
          double d1 = Double.parseDouble(k[6]);
          c.geom("geom1").create("cylL", "Cylinder");
          c.geom("geom1").feature("cylL").set("r", "10"); c.geom("geom1").feature("cylL").set("h", "" + d1);
          c.geom("geom1").feature("cylL").set("pos", new String[]{"0", "0", "8.5"});
          zLow = 8.5 + d1 / 2; zUp = 8.5 + d1 + (3 - d1) / 2;
        }
        if (kind.equals("V")) {
          double rv = Double.parseDouble(k[6]), hv = Double.parseDouble(k[7]);
          c.geom("geom1").create("cylV", "Cylinder");
          c.geom("geom1").feature("cylV").set("r", "" + rv); c.geom("geom1").feature("cylV").set("h", "" + hv);
          c.geom("geom1").feature("cylV").set("pos", new String[]{"0", "0", "" + (10 - hv / 2)});
          zLow = 10.0; zUp = 8.5 + (1.5 - hv / 2) / 2;          // void (on the axis) and glass below it
        }
        c.geom("geom1").run();
        // selections by coordinates
        ball(c, "bG1", 8.25); ball(c, "bG2", 4.0); ball(c, "bT1", 11.75); ball(c, "bT2", 16.0);
        ball(c, "bA", 19.5);
        union(c, "selG", new String[]{"bG1", "bG2"}); union(c, "selT", new String[]{"bT1", "bT2"});
        try { c.selection().remove("selEc"); } catch (Exception e) {}
        c.selection().create("selEc", "Complement"); c.selection("selEc").set("entitydim", "3");
        c.selection("selEc").set("input", new String[]{"selG"});
        try { c.selection().remove("selGb"); } catch (Exception e) {}
        c.selection().create("selGb", "Adjacent"); c.selection("selGb").set("input", new String[]{"selG"});
        ball(c, "bL", zLow); ball(c, "bU", zUp);
        if (kind.equals("L")) union(c, "selGlass", new String[]{"bL", "bU"});
        else if (kind.equals("V")) { ball(c, "bGl", zUp); union(c, "selGlass", new String[]{"bGl"}); }
        else union(c, "selGlass", new String[]{"bU"});
        m.component("comp1").physics("ec").selection().named("selEc");
        m.component("comp1").physics("ec").feature("term1").selection().named("selT");
        m.component("comp1").physics("ec").feature("gnd1").selection().named("selGb");
        // materials: air everywhere (mat1), glass mat2 (upper layer / whole gap), mat3 lower layer or void
        c.material("mat2").selection().named(kind.equals("L") ? "bU" : "selGlass");
        if (kind.equals("U")) {
          c.material("mat2").propertyGroup("def").set("relpermittivity", iso(k[2]));
          c.material("mat2").propertyGroup("def").set("electricconductivity", iso(k[3] + "[S/m]"));
        } else if (kind.equals("D")) {
          m.param().set("einf", k[2]); m.param().set("de", k[4]); m.param().set("tau", k[5] + "[s]");
          c.material("mat2").propertyGroup("def").set("relpermittivity", iso("einf+de/(1+i*2*pi*freq*tau)"));
          c.material("mat2").propertyGroup("def").set("electricconductivity", iso(k[3] + "[S/m]"));
        } else {
          // L: k = cid,kind,eps2,sig2,eps1,sig1,d1 ; V: k = cid,kind,eps,sig,-,-,rv,hv
          c.material("mat2").propertyGroup("def").set("relpermittivity", iso(k[2]));
          c.material("mat2").propertyGroup("def").set("electricconductivity", iso(k[3] + "[S/m]"));
          c.material().create("mat3", "Common");
          c.material("mat3").selection().named(kind.equals("L") ? "bL" : "bL");
          String e3 = kind.equals("L") ? k[4] : "1", s3 = kind.equals("L") ? k[5] : "0";
          c.material("mat3").propertyGroup("def").set("relpermittivity", iso(e3));
          c.material("mat3").propertyGroup("def").set("electricconductivity", iso(s3 + "[S/m]"));
        }
        c.mesh("mesh1").run();
        m.study("std1").feature("freq").set("plist", k[k.length - 1]);
        long t0 = System.currentTimeMillis();
        m.study("std1").run();
        out("SOLVETIME," + k[0] + "," + (System.currentTimeMillis() - t0) / 1000.0 + "," + c.mesh("mesh1").getNumElem());
        // evaluations on a dataset without selection
        m.result().dataset().create("dsN", "Solution"); m.result().dataset("dsN").set("solution", "sol1");
        m.result().numerical().create("gy", "EvalGlobal"); m.result().numerical("gy").set("data", "dsN");
        m.result().numerical("gy").set("expr", new String[]{"real(ec.Y11)", "imag(ec.Y11)"});
        m.result().table().create("tgy", "Table"); m.result().numerical("gy").set("table", "tgy");
        m.result().numerical().create("lq", "IntVolume"); m.result().numerical("lq").set("data", "dsN");
        m.result().numerical("lq").selection().named(kind.equals("V") ? "selGlass" : (kind.equals("L") ? "selGlass" : "selGlass"));
        m.result().numerical("lq").set("expr", new String[]{"ec.Qrh"});
        m.result().table().create("tlq", "Table"); m.result().numerical("lq").set("table", "tlq");
        dump(m, "gy", "tgy", "GY", k[0]); dump(m, "lq", "tlq", "LQ", k[0]);
        if (kind.equals("L") || kind.equals("V")) {
          m.result().numerical().create("av", "AvVolume"); m.result().numerical("av").set("data", "dsN");
          m.result().numerical("av").selection().named("bL"); m.result().numerical("av").set("expr", new String[]{"ec.normE"});
          m.result().table().create("tav", "Table"); m.result().numerical("av").set("table", "tav");
          m.result().numerical().create("av2", "AvVolume"); m.result().numerical("av2").set("data", "dsN");
          m.result().numerical("av2").selection().named(kind.equals("L") ? "bU" : "bGl");
          m.result().numerical("av2").set("expr", new String[]{"ec.normE"});
          m.result().table().create("tav2", "Table"); m.result().numerical("av2").set("table", "tav2");
          m.result().numerical().create("mx", "MaxVolume"); m.result().numerical("mx").set("data", "dsN");
          m.result().numerical("mx").selection().named("bL"); m.result().numerical("mx").set("expr", new String[]{"ec.normE"});
          m.result().table().create("tmx", "Table"); m.result().numerical("mx").set("table", "tmx");
          dump(m, "av", "tav", "AV1", k[0]); dump(m, "av2", "tav2", "AV2", k[0]); dump(m, "mx", "tmx", "MX1", k[0]);
        }
        ModelUtil.remove("cap");
      } catch (Exception e) { out("FAIL," + k[0] + "," + e.toString().replace("\n", " ")); try { ModelUtil.remove("cap"); } catch (Exception e2) {} }
    }
  }
}
'''


def case_row(c, freqs):
    """Flatten a case dict into the string array of the Java class (last element: frequency list)."""
    f = " ".join(f"{v:.6g}" for v in freqs)
    kind = c["kind"]
    if kind == "U":
        row = [c["cid"], "U", f'{c["eps"]:.6g}', f'{c["sig"]:.6g}', "0", "0"]
    elif kind == "D":
        row = [c["cid"], "D", f'{c["einf"]:.6g}', f'{c["sig"]:.6g}', f'{c["de"]:.6g}', f'{c["tau"]:.6g}']
    elif kind == "L":
        row = [c["cid"], "L", f'{c["eps2"]:.6g}', f'{c["sig2"]:.6g}', f'{c["eps1"]:.6g}', f'{c["sig1"]:.6g}', f'{c["d1"]:.6g}']
    else:
        row = [c["cid"], "V", f'{c["eps"]:.6g}', f'{c["sig"]:.6g}', "0", "0", f'{c["rv"]:.6g}', f'{c["hv"]:.6g}']
    return row + [f]


if __name__ == "__main__":
    cls, spec = sys.argv[1], json.load(open(sys.argv[2]))
    freqs = spec["freqs"]
    rows = [case_row(c, freqs) for c in spec["cases"]]
    java = TEMPLATE % dict(mph=MPH, cls=cls, cases="{" + ",".join("{" + ",".join(json.dumps(v) for v in r) + "}" for r in rows) + "}")
    open(cls + ".java", "w", encoding="utf-8").write(java)
    B = os.environ.get("COMSOLCOMPILE", "C:/Program Files/COMSOL/COMSOL63/Multiphysics/bin/win64/comsolcompile.exe")
    subprocess.run([B, cls + ".java"], check=True)
