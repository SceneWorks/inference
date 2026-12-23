"""Pure PEFT oracle metadata, arithmetic and refusal tests; no tensor execution."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.ci import glimmer_adapter_reference as ctrl
from scripts.ci import glimmer_adapter_reference_formats as fmt
from scripts.ci import glimmer_adapter_reference_artifact as artifact
from scripts.ci import glimmer_quant_reference as quant
from scripts.ci import glimmer_training_reference as training
from scripts.check_model_inference_policy import automatic_jobs, workflow_errors
from scripts.media_campaign_supervisor import canonical, load_policy, runtime_guarded_admission


class AdapterReferenceTests(unittest.TestCase):
    def setUp(self):
        self.source = "a"*40
        self.bf16 = dict(source_sha="b"*40,run_id=5,run_attempt=1,artifact_id=6,artifact_sha256="c"*64)
        self.quant = dict(self.bf16,run_id=7,artifact_id=8)
        self.adapted = dict(self.bf16,run_id=9,artifact_id=10)
        self.manifest = json.loads((ctrl.ROOT/fmt.MODEL_FILES).read_bytes())

    def request(self, build="bf16", mode="native-bf16kv", gpu=1):
        origin = fmt.ORIGINS[build]
        return dict(selection=ctrl.SELECTION, source_sha=self.source, build=build, mode=mode, policy=f"glimmer-adapter-reference-gpu{gpu}-v1",
                    adapter_origin=origin, adapter_digest=fmt.FIXTURE_DIGESTS[origin], download_missing=True, bf16_reference=self.bf16,
                    base_reference=self.bf16 if build=="bf16" else self.quant, adapted_bf16_reference=self.adapted if build.endswith("_q8") else None)

    def test_nine_modes_two_exact_cuda_policies_and_pinned_pairings(self):
        count = 0
        for build, modes in fmt.MODES.items():
            for mode in modes:
                count += 1
                for gpu in (0,1):
                    req = self.request(build,mode,gpu)
                    policy = ctrl.exact_request(req,self.source)
                    self.assertEqual(policy["cudaDeviceUuid"],quant.GPU0 if gpu==0 else quant.GPU1)
                    self.assertEqual(policy["childGpuCapBytes"],80*1024**3)
                    adapter=fmt.binding(build,req["adapter_origin"],req["adapter_digest"], self.manifest)
                    self.assertEqual(adapter["tensor_count"],16)
                    self.assertEqual(adapter["live_tensor_bytes"],546816)
                    self.assertEqual(len(adapter["targets"]),8)
        self.assertEqual(count,9)
        bf16=fmt.binding("bf16","bf16",fmt.FIXTURE_DIGESTS["bf16"],self.manifest)
        for build in ("mlx_q8","candle_q8"):
            derived=fmt.binding(build,"bf16",fmt.FIXTURE_DIGESTS["bf16"],self.manifest)
            self.assertEqual(derived["sha256"],bf16["sha256"])
            self.assertEqual(derived["base_revision"],bf16["base_revision"])
        for build in ("int4","nvfp4"):
            exact=fmt.binding(build,build,fmt.FIXTURE_DIGESTS[build],self.manifest)
            self.assertEqual(exact["bf16_origin_transfer"],"refused-unqualified-bf16-origin-to-distinct-qad")
            with self.assertRaisesRegex(ValueError,"BF16-origin transfer"):
                fmt.binding(build,"bf16",fmt.FIXTURE_DIGESTS["bf16"],self.manifest)

    def test_wrong_pair_mode_coordinate_and_artifact_refused_before_execution(self):
        with self.assertRaises(ValueError):
            ctrl.exact_request(self.request("candle_q8", "native-bf16kv"), self.source)
        original=self.request("int4","w4a8-bf16kv")
        for change in (dict(selection="all"),dict(policy="unbounded"),dict(source_sha="main"),dict(download_missing=1),dict(extra=True),
                       dict(mode="mixed-bf16kv"),dict(adapter_origin="bf16",adapter_digest=fmt.FIXTURE_DIGESTS["bf16"]),
                       dict(adapter_digest="sha256:"+"a"*64),dict(base_reference=dict(self.quant,run_id=True)),
                       dict(adapted_bf16_reference=self.adapted)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctrl.exact_request(dict(original,**change),self.source)
        with self.assertRaises(ValueError):
            ctrl.exact_request(dict(self.request("mlx_q8"), adapted_bf16_reference=None),self.source)
        with self.assertRaises(ValueError):
            ctrl.exact_request(dict(self.request(),base_reference=self.quant),self.source)
        modified=deepcopy(self.manifest)
        next(row for row in modified["builds"] if row["build"]=="int4")["reference_adapter_digest"] = fmt.FIXTURE_DIGESTS["bf16"]
        with self.assertRaises(ValueError):
            fmt.binding("int4","int4",fmt.FIXTURE_DIGESTS["int4"],modified)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); folder=root/"bf16"; folder.mkdir()
            for name in fmt.FILES:
                (folder/name).write_bytes((fmt.DATA/"peft/bf16"/name).read_bytes())
            fmt.binding("bf16","bf16",fmt.FIXTURE_DIGESTS["bf16"],self.manifest,root)
            path=folder/"adapter_model.safetensors"; data=bytearray(path.read_bytes()); data[-1]^=1; path.write_bytes(data)
            with self.assertRaisesRegex(ValueError,"fixture bytes"):
                fmt.binding("bf16","bf16",fmt.FIXTURE_DIGESTS["bf16"],self.manifest,root)

    def test_exact_fixture_target_shapes_and_rs_lora_scales(self):
        targets=fmt.target_map()
        gate=targets[fmt.LANGUAGE+"0.self_attn.gate_proj"]
        self.assertEqual((gate["rank"],gate["alpha"],gate["scale"]),(2,2,2/math.sqrt(2)))
        mlp=targets[fmt.LANGUAGE+"51.mlp.gate_proj"]
        self.assertEqual((mlp["rank"],mlp["alpha"],mlp["scale"]),(1,3,3.0))
        header=fmt.expected_header()
        for origin in fmt.FIXTURE_DIGESTS:
            path=fmt.DATA/"peft"/origin/"adapter_model.safetensors"
            self.assertEqual(fmt.quant.read_shard_header(path),header)
            factors=fmt.factor_payloads(path)
            self.assertEqual(set(factors),set(header))
            self.assertTrue(all(any(data) for data in factors.values()))

    def test_actual_fixture_residual_and_rounding_arithmetic_without_model_execution(self):
        adapter=fmt.binding("bf16","bf16",fmt.FIXTURE_DIGESTS["bf16"],self.manifest)
        fixture=fmt.DATA/"peft/bf16"
        factors=fmt.factor_payloads(fixture/"adapter_model.safetensors")
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for target, slot in adapter["targets"].items():
                inputs, outputs, rank = slot["in_features"],slot["out_features"],slot["rank"]
                x=[1.] + [0.]*(inputs-1)
                a,b=factors[slot["a_key"]],factors[slot["b_key"]]
                mid=[a[i*inputs] for i in range(rank)]
                residual=[artifact.f32(math.fsum(b[j*rank+i]*mid[i] for i in range(rank))*slot["scale"]) for j in range(outputs)]
                base=[1.]*outputs
                adapted=[artifact.round_bf16(artifact.f32(1+v)) for v in residual]
                for key,values in dict(input=x,base=base,residual=residual,adapted=adapted).items():
                    (root/artifact.witness_file(target,key)).write_bytes(struct.pack(f"<{len(values)}f",*values))
            result=artifact.verify_witnesses(root,adapter,fixture)
            self.assertEqual(set(result),set(adapter["targets"]))
            target=next(iter(result))
            bad=root/artifact.witness_file(target,"residual")
            old=bad.read_bytes(); bad.write_bytes(struct.pack("<f",10.)+old[4:])
            with self.assertRaisesRegex(ValueError,"original-input residual"):
                artifact.verify_witnesses(root,adapter,fixture)
            bad.write_bytes(old)
            bad=root/artifact.witness_file(target,"adapted")
            old=bad.read_bytes(); bad.write_bytes(struct.pack("<f",10.)+old[4:])
            with self.assertRaisesRegex(ValueError,"single-rounded PEFT"):
                artifact.verify_witnesses(root,adapter,fixture)

    def test_native_rows_bind_exact_case_shape_and_independent_limits(self):
        case=dict(name="small",input_ids=[7],forced_ids=[2],media=[])
        shape=[2,3]
        req=self.request()
        with tempfile.TemporaryDirectory() as directory, patch.object(artifact,"cases",return_value=[case]), patch.object(artifact,"matrix_shapes",return_value={"logits":shape}):
            path=Path(directory); base=path/"base"; base.mkdir(); root=path/"adapted"; root.mkdir()
            def save(file, values):
                file.write_bytes(struct.pack(f"<{len(values)}f",*values))
            save(base/"small.logits.bf16.f32le",[1.,2.,3.,1.,2.,3.])
            save(root/"small.logits.primary.f32le",[1.,2.,4.,1.,2.,4.])
            save(root/"small.logits.shadow.f32le",[1.,2.,4.,1.,2.,4.])
            (root/"manifest.json").write_bytes(canonical(dict(request=req)))
            native=path/"candidate"
            save(native,[1.,2.,4.,1.,2.,4.])
            result=artifact.verify_native_rows(native,root,req,case,"logits",shape,base,None)
            self.assertEqual(result["stable_top_ids"],2)
            self.assertGreater(result["unadapted_delta"]["max_relative_abs"],0.)
            with self.assertRaises(ValueError):
                artifact.verify_native_rows(native,root,dict(req,adapter_digest="foreign"),case,"logits",shape,base,None)
            for invalid,key,dims in ((dict(case,input_ids=[8]),"logits",shape),(case,"tap1",shape),(case,"logits",[3,2])):
                with self.assertRaises(ValueError):
                    artifact.verify_native_rows(native,root,req,invalid,key,dims,base,None)
            save(native,[1.,2.,4.,1.,3.,4.])
            with self.assertRaisesRegex(ValueError,"exceeds independent bound"):
                artifact.verify_native_rows(native,root,req,case,"logits",shape,base,None)

    def test_q8_fidelity_gate_requires_same_independently_adapted_rows(self):
        req=self.request("mlx_q8")
        result=dict(name="short",logits=dict(unadapted_delta={"max_relative_abs":.1},adapted_bf16_fidelity={k:v/2 for k,v in fmt.Q8_FIDELITY.items()}))
        with patch.object(artifact,"matrix_shapes",return_value={"logits":[1,3]}):
            self.assertTrue(artifact.decisions(req,[result])["adapted_bf16_fidelity"]["passed"])
            result["logits"]["adapted_bf16_fidelity"]["max_relative_rmse"]=1.
            with self.assertRaisesRegex(ValueError,"adapted Q8 fidelity") as error:
                artifact.decisions(req,[result])
            self.assertEqual(json.loads(str(error.exception).split(" failed ")[1]), {
                "max_relative_rmse": {"limit": .1, "observed": {"short.logits": 1.}}})
        result["logits"]["unadapted_delta"]["max_relative_abs"]=0.
        with self.assertRaisesRegex(ValueError,"no actual adapted logit change"):
            artifact.decisions(req,[result])

    def test_all_failed_fidelity_metrics_fit_the_controller_log_tail(self):
        matrices = artifact.cases()
        expected = {key: dict(limit=limit, observed={}) for key, limit in fmt.Q8_FIDELITY.items()}
        for item in matrices:
            for matrix in artifact.matrix_shapes(item):
                values = {}
                for key, record in expected.items():
                    if matrix == "logits" or not key.startswith("max_case_mean_"):
                        values[key] = record["observed"][f"{item['name']}.{matrix}"] = sys.float_info.max
                item[matrix] = dict(adapted_bf16_fidelity=values)
            item["logits"]["unadapted_delta"] = {"max_relative_abs": .1}
        with self.assertRaisesRegex(ValueError, "adapted Q8 fidelity") as error:
            artifact.decisions(self.request("candle_q8", "w8a16-bf16kv"), matrices)
        message = str(error.exception)
        self.assertLess(len(message.encode()), 7000)
        self.assertEqual(json.loads(message.split(" failed ")[1]), expected)

    def test_plan_binds_source_and_fixture_without_model_imports(self):
        req=self.request("nvfp4","mixed-bf16kv")
        with patch.object(ctrl,"repository_identity",return_value=dict(revision=self.source,tree="d"*40)), \
             patch.object(ctrl,"verify_references_ancestry") as ancestry:
            plan=ctrl.plan(req,self.source)
            ancestry.assert_called_once_with(req,self.source)
            self.assertEqual(plan["model"]["build"],"nvfp4")
            self.assertEqual(plan["adapter"]["origin"],"nvfp4")
        for name in ("torch","numpy","safetensors","mlx"):
            self.assertNotIn(name,sys.modules)

    def test_reference_supervision_requires_actual_adapter_payload(self):
        request=self.request("nvfp4","mixed-bf16kv")
        policy=ctrl.exact_request(request,self.source); model=fmt.model_for("nvfp4",self.manifest)
        adapter=fmt.binding("nvfp4","nvfp4",fmt.FIXTURE_DIGESTS["nvfp4"],self.manifest)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"policy.json"; path.write_bytes(canonical(policy)); admission=runtime_guarded_admission(load_policy(path))
        admission.update(hostAvailableBytes=policy["childFootprintCapBytes"]+policy["hostFreeReserveBytes"],
                         gpuAvailableBytes=policy["childGpuCapBytes"]+policy["gpuFreeReserveBytes"])
        owned=dict(scope="supervisor-owned-windows-job",root_pid=12,root_returncode=0,waited_returncode=0,job_member_pids=[],owned_pids=[])
        process=dict(pid=12,returncode=0,owned_completion=owned,admission=admission,peak_host_bytes=40*1024**3,host_free_at_launch=admission["hostAvailableBytes"],
                     gpu_free_at_launch=admission["gpuAvailableBytes"],peak_gpu_bytes=None,samples=[dict(phase="process-sample",peak_bytes=30*1024**3),
                         dict(phase="cuda-global-used-upper-bound-sample",cudaDeviceUuid=quant.GPU1,gpuFreeBytes=40*1024**3,childGlobalUsedGrowthBytes=30*1024**3,globalUsedUpperBoundBytes=40*1024**3)])
        claim=dict(device_uuid=quant.GPU1,physical_index=1,lease_released=True,post_execution_verified=True,owned_execution_completion=owned)
        supervision=dict(device_claim=claim,process=process)
        device=dict(uuid=quant.GPU1,ordinal=0,visible=1,name="fixture",cuda="13.0",compute_capability=[12,0],total_bytes=96*1024**3,
                    peak_allocated_bytes=25*1024**3,peak_reserved_bytes=30*1024**3,operator_witnesses=sorted(adapter["targets"]),real=dict(passes=14,tensor_count=model["tensor_count"],
                    live_tensor_bytes=model["live_tensor_bytes"],allocated_after_load_bytes=20*1024**3,adapter_tensor_count=16,adapter_live_tensor_bytes=adapter["live_tensor_bytes"]))
        ctrl.verify_execution(device,supervision,model,adapter,request["policy"])
        for change in (dict(adapter_live_tensor_bytes=0),dict(adapter_tensor_count=15),dict(allocated_after_load_bytes=model["live_tensor_bytes"])):
            with self.assertRaises(ValueError):
                ctrl.verify_execution(dict(device,real=dict(device["real"],**change)),supervision,model,adapter,request["policy"])
        with self.assertRaises(ValueError):
            ctrl.verify_execution(device,dict(supervision,device_claim=dict(claim,physical_index=0)),model,adapter,request["policy"])
        with self.assertRaises(ValueError):
            ctrl.verify_execution(dict(device,operator_witnesses=[]),supervision,model,adapter,request["policy"])

    def test_receipt_replay_rejects_resealed_identity_and_residual_decisions(self):
        req=self.request()
        files,model,adapter=ctrl.closure(req)
        policy=ctrl.exact_request(req,self.source)
        inputs=dict(bf16_receipt_sha256="b"*64,base_receipt_sha256="b"*64,adapted_bf16_receipt_sha256=None)
        case=dict(name="small",input_ids=[7],forced_ids=[8],media=[])
        computed=dict(case,logits=dict(unadapted_delta={"max_relative_abs":0.1}))
        decision=artifact.decisions(req,[computed]); witness={"fixture":"real"}; device={"scope":"fixture"}
        conditions=dict(source_sha=self.source,dtype="bfloat16", shadow_dtype="float32",torch="2.11.0+cu130",device="cuda:0",
                        device_uuid=policy["cudaDeviceUuid"],tf32=False,teacher_forced=True,query_tile=128,output_row_tile=1024,
                        reference_script_sha256=files[ctrl.CHILD])
        manifest=dict(schema=artifact.SCHEMA,request=req,model=model,adapter=adapter,sources=artifact.quant.source_metadata(),
                      calibration=fmt.CALIBRATION,conditions=conditions,**inputs,cases=[computed],witnesses=witness,
                      decisions=decision,q8_producer_identity=None,nvfp4_scalar_bits={})
        with tempfile.TemporaryDirectory() as directory, patch.object(artifact,"inventory",return_value={"receipt.json","manifest.json","device.json"}), \
                patch.object(artifact,"cases",return_value=[case]), patch.object(artifact,"matrix_shapes",return_value={"logits":[2,3]}), \
                patch.object(artifact,"matrix_record",return_value=computed["logits"]), patch.object(artifact,"verify_witnesses",return_value=witness), \
                patch.object(artifact,"reference_bindings",return_value=inputs), patch.object(ctrl,"verify_execution") as execution:
            root=Path(directory)
            (root/"device.json").write_bytes(canonical(device))
            def seal(value):
                (root/"manifest.json").write_bytes(canonical(value))
                receipt=dict(source_sha=self.source,run_id=11,run_attempt=1,request=req,policy=policy,model=model,adapter=adapter,
                             reference_files=files,manifest_sha256=artifact.quant.file_digest(root/"manifest.json"),device=device,supervision={},**inputs)
                (root/"receipt.json").write_bytes(canonical(receipt))
            seal(manifest)
            self.assertEqual(artifact.verify_directory(root,self.source,11,1,root,root,None),artifact.quant.file_digest(root/"receipt.json"))
            execution.assert_called_once_with(device,{},model,adapter,req["policy"])
            seal(dict(manifest,witnesses={"fixture":"forged"}))
            with self.assertRaisesRegex(ValueError,"residual or fidelity"):
                artifact.verify_directory(root,self.source,11,1,root,root,None)
            seal(dict(manifest,decisions={"actual_unadapted_logit_delta":0.9}))
            with self.assertRaisesRegex(ValueError,"residual or fidelity"):
                artifact.verify_directory(root,self.source,11,1,root,root,None)
            seal(manifest)
            receipt=artifact.quant.read_json(root/"receipt.json")
            for change in (dict(source_sha="d"*40),dict(adapter=dict(adapter,adapter_digest="foreign")),dict(base_receipt_sha256="f"*64),dict(policy=quant.POLICY)):
                (root/"receipt.json").write_bytes(canonical(dict(receipt,**change)))
                with self.assertRaisesRegex(ValueError,"receipt source"):
                    artifact.verify_directory(root,self.source,11,1,root,root,None)

    def test_archive_refuses_wrong_outer_caller_or_digest_before_extracting(self):
        coordinate=dict(source_sha=self.source,run_id=11,run_attempt=1,artifact_id=12,artifact_sha256="f"*64)
        run=dict(id=11,run_attempt=1,head_sha=self.source,event="workflow_dispatch",path=ctrl.WORKFLOW,status="completed",conclusion="success",
                 head_repository={"full_name":"SceneWorks/inference"})
        meta=dict(id=12,expired=False,workflow_run={"id":11,"head_sha":self.source},name=f"glimmer-adapter-reference-{self.source}-11-1",digest="sha256:"+coordinate["artifact_sha256"])
        with tempfile.TemporaryDirectory() as directory, patch.object(ctrl,"verify_ancestor"), patch.object(artifact.bf16,"api",side_effect=[run,meta]) as api:
            root=Path(directory)/"artifact"
            with self.assertRaisesRegex(ValueError,"exact successful manual"):
                artifact.fetch(coordinate,root,root,root,None,self.source,("bf16","native-bf16kv","bf16",fmt.FIXTURE_DIGESTS["bf16"]))
            self.assertFalse(root.exists())
            run["path"]=ctrl.CALLER
            api.side_effect=[dict(run,conclusion="failure"),meta]
            with self.assertRaisesRegex(ValueError,"exact successful manual"):
                artifact.fetch(coordinate,root,root,root,None,self.source,("mlx_q8","native-bf16kv","bf16",fmt.FIXTURE_DIGESTS["bf16"]))
            self.assertFalse(root.exists())
            api.side_effect=[run,meta,b"not archive"]
            with self.assertRaisesRegex(ValueError,"archive digest"):
                artifact.fetch(coordinate,root,root,root,None,self.source,("bf16","native-bf16kv","bf16",fmt.FIXTURE_DIGESTS["bf16"]))
            self.assertFalse(root.exists())

    def test_manual_route_preserves_immutable_quant_and_training_routes(self):
        text=(ctrl.ROOT/ctrl.CALLER).read_text()
        old=subprocess.check_output(["git","show","5ec3c7018edff37425a493488a786cb0cabb6e51:"+ctrl.CALLER],cwd=ctrl.ROOT,text=True)
        self.assertEqual(quant.caller_route_fragment(old),quant.caller_route_fragment(text))
        self.assertEqual(training.caller_route(old),training.caller_route(text))
        self.assertEqual(ctrl.caller_route(text)["profile"],ctrl.SELECTION)
        bad=text.replace("request: ${{ inputs.glimmer_qualification_request }}","request: ${{ inputs.glimmer_quant_reference_request }}")
        with self.assertRaises(ValueError): ctrl.caller_route(bad)
        caller=yaml.safe_load(text)
        self.assertLessEqual(len(caller[True]["workflow_dispatch"]["inputs"]),25)
        jobs=automatic_jobs(caller,"workflow_dispatch",{"inputs.profile":{ctrl.SELECTION}})
        self.assertEqual({k for k,v in jobs.items() if v},{"validate-selection",ctrl.SELECTION})
        for event in ("push","pull_request","schedule"):
            self.assertFalse(automatic_jobs(caller,event).get(ctrl.SELECTION,True))
        workflow=yaml.safe_load((ctrl.ROOT/ctrl.WORKFLOW).read_text())
        self.assertEqual(set(workflow[True]),{"workflow_call"})
        self.assertTrue(all(job["if"]=="github.event_name == 'workflow_dispatch'" for job in workflow["jobs"].values()))


if __name__ == "__main__":
    unittest.main()
