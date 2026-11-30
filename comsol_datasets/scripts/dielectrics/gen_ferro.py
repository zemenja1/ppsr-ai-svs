"""Generate a COMSOL batch class that runs cases of the Application Library model ferroelectric_hysteresis.mph
(ACDC_Module/Devices,_Capacitive/ferroelectric_hysteresis: PZT-5A disc actuator, 2D axisymmetric electrostatics,
Jiles-Atherton ferroelectric hysteresis). Each case sets the Jiles-Atherton parameters Ps, a, alpha, c, k and the
voltage amplitude Vmax, switches off the parametric sweep over Vmax and runs the auxiliary sweep over the time
parameter t (V0 = Vmax sin(2 pi t)). Usage:

    python gen_ferro.py <Class> <cases.json>
    comsolbatch -inputfile <Class>.class -nosave > <Class>.out

Output lines:  PE,<cid>,t,E_z,P_z  at the centre of the actuator (point 1), per step of t.
FE_MPH: path of ferroelectric_hysteresis.mph. COMSOLCOMPILE: path of comsolcompile.
"""
import os, sys, json, subprocess
MPH = os.environ.get("FE_MPH", "ferroelectric_hysteresis.mph").replace(chr(92), "/")
TEMPLATE = r'''
import com.comsol.model.*;
import com.comsol.model.util.*;
public class %(cls)s {
  static void out(String s) { System.out.println(s); System.out.flush(); }
  public static void main(String[] a) {
    Model m;
    try { m = ModelUtil.load("fe", "%(mph)s"); } catch (java.io.IOException e) { throw new RuntimeException(e); }
    try { m.study("std1").feature("param").active(false); } catch (Exception e) { out("WARN,param " + e); }
    m.study("std1").feature("stat").set("plistarr", new String[]{"%(tlist)s"});
    m.result().numerical().create("pe", "EvalPoint");
    m.result().numerical("pe").set("data", "dset1");
    m.result().numerical("pe").selection().set(new int[]{1});
    m.result().numerical("pe").set("expr", new String[]{"es.EZ", "es.PZ"});
    m.result().table().create("tpe", "Table"); m.result().numerical("pe").set("table", "tpe");
    String[][] cases = %(cases)s;
    for (String[] k : cases) {
      out("CASE," + String.join(";", k));
      try {
        m.param().set("Ps", k[1] + "[C/m^2]"); m.param().set("a", k[2] + "[V/m]"); m.param().set("alpha", k[3] + "[m/F]");
        m.param().set("c", k[4]); m.param().set("k", k[5] + "[V/m]"); m.param().set("Vmax", k[6] + "[V]");
        long t0 = System.currentTimeMillis();
        m.study("std1").run();
        out("SOLVETIME," + k[0] + "," + (System.currentTimeMillis() - t0) / 1000.0);
        m.result().table("tpe").clearTableData();
        m.result().numerical("pe").setResult();
        double[][] d = m.result().table("tpe").getReal();
        for (double[] r : d) { StringBuilder sb = new StringBuilder("PE," + k[0]); for (double v : r) sb.append(",").append((float) v); out(sb.toString()); }
      } catch (Exception e) { out("FAIL," + k[0] + "," + e.toString().replace("\n", " ")); }
    }
  }
}
'''

if __name__ == "__main__":
    cls, spec = sys.argv[1], json.load(open(sys.argv[2]))
    rows = [[c["cid"]] + [f'{c[p]:.6g}' for p in ("Ps", "a", "alpha", "c", "k", "Vmax")] for c in spec["cases"]]
    java = TEMPLATE % dict(mph=MPH, cls=cls, tlist=spec.get("tlist", "range(0,0.005,3)"),
                           cases="{" + ",".join("{" + ",".join(json.dumps(v) for v in r) + "}" for r in rows) + "}")
    open(cls + ".java", "w", encoding="utf-8").write(java)
    B = os.environ.get("COMSOLCOMPILE", "C:/Program Files/COMSOL/COMSOL63/Multiphysics/bin/win64/comsolcompile.exe")
    subprocess.run([B, cls + ".java"], check=True)
