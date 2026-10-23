(* Decode the published planar-graph data of arXiv:2503.15593 (Bourjaily, He, Shi, Tang) into plain text.

   math -noprompt -script scripts/decode_published.wl <local_data dir> <out dir> <loop> [<loop> ...]

   <local_data dir> holds planar_graph_data_<L>.txt from https://huggingface.co/datasets/shicanxin/correlator_12loops
   (each file is one Mathematica Compress string). For every loop L this writes <out dir>/f_graph_<L>.txt, one line per
   plane-embedded denominator graph, "dial|coefficients|numerators", exactly the strings that the authors' package
   correlator_tools.m returns as planarGraphStrings[L]. *)
args = If[Length[$ScriptCommandLine] > 1, Rest[$ScriptCommandLine],
   Drop[$CommandLine, First[FirstPosition[$CommandLine, "-script"]] + 1]];   (* math -script sets only $CommandLine *)
If[Length[args] < 3, Print["usage: math -noprompt -script decode_published.wl <local_data dir> <out dir> <loop>..."]; Exit[2]];
{local, out} = args[[1 ;; 2]];
loops = ToExpression /@ args[[3 ;;]];
If[! DirectoryQ[out], CreateDirectory[out]];
Do[
  Module[{src = FileNameJoin[{local, "planar_graph_data_" <> ToString[L] <> ".txt"}], strs, dst, t0 = AbsoluteTime[]},
    If[! FileExistsQ[src], Print["missing ", src]; Exit[3]];
    strs = Uncompress[First[ReadList[src, String]]];
    dst = FileNameJoin[{out, "f_graph_" <> ToString[L] <> ".txt"}];
    Export[dst, strs, "Lines"];
    Print["loop " <> ToString[L] <> ": " <> ToString[Length[strs]] <> " rows -> " <> dst <> " (" <>
      ToString[Round[AbsoluteTime[] - t0]] <> " s)"]],
  {L, loops}];
