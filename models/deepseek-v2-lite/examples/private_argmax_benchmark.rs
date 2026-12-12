//! Private benchmark overlay. Not an end-to-end V2 model verifier.
//! The legacy graph excludes its final Argmax; V2 verifies that operation
//! against the actual forward logits via a direct verifier-side evaluation.
use std::{fs, path::Path, time::Instant};
use zkie_core::{common::{field::XorShift64, fixed_point::to_i64}, pcs::whir::Whir};
use zkie_models_deepseek_v2_lite::{build_deepseek, VOCAB, VOCAB_PAD};
use zkie_ops::{argmax_v2_combined_testonly::benchmark_forward_logits, compose::{commit_model_weights,prove_committed_shard_dag,verify_committed_shard_dag,verify_sequence_shift,Op,Store}};


fn main() {
    let start=Instant::now();
    let m:usize=std::env::var("DEEPSEEK_SEQ").expect("DEEPSEEK_SEQ required").parse().unwrap();
    assert!(m==16 || m==512);
    let dir=std::env::var("DEEPSEEK_BENCH_DIR").expect("DEEPSEEK_BENCH_DIR required");
    let refpath=std::env::var("DEEPSEEK_FLOAT_REFERENCE").expect("DEEPSEEK_FLOAT_REFERENCE required");
    let fixed_path=std::env::var("DEEPSEEK_FIXED_REFERENCE").expect("DEEPSEEK_FIXED_REFERENCE required");
    let prompt_path=std::env::var("DEEPSEEK_PROMPT").expect("DEEPSEEK_PROMPT required");
    let prompt_raw=fs::read(prompt_path).expect("independent prompt");
    assert!(!prompt_raw.is_empty() && prompt_raw.len()%4==0);
    let prompt:Vec<u32>=prompt_raw.chunks_exact(4).map(|c|u32::from_le_bytes(c.try_into().unwrap())).collect();
    let cache=std::env::var("DEEPSEEK_COMMIT_CACHE").expect("DEEPSEEK_COMMIT_CACHE required");
    assert!(Path::new(&cache).is_absolute() && Path::new(&cache).is_dir());
    assert_eq!(fs::read_dir(&cache).unwrap().count(),0,"cache must be fresh and empty");
    let raw=fs::read(refpath).expect("reference"); assert_eq!(raw.len(),m*4);
    let reference:Vec<u32>=raw.chunks_exact(4).map(|c|u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(reference.iter().all(|&id| (id as usize)<VOCAB));
    let fixed_raw=fs::read(fixed_path).expect("fixed reference"); assert_eq!(fixed_raw.len(),m*4);
    let fixed:Vec<u32>=fixed_raw.chunks_exact(4).map(|c|u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(fixed.iter().all(|&id| (id as usize)<VOCAB));
    assert_eq!(fs::canonicalize(&dir).unwrap(),fs::canonicalize("models/deepseek-v2-lite/weights").expect("task-owned cwd weights alias"),"builder contains fixed relative paths");
    let mut store=Store::new(); let mut ops=Vec::new();
    let (_,raw_logits,tokens,out)=build_deepseek(&mut store,&mut ops,&dir,m,16);
    let logits = match ops.pop() {Some(Op::Argmax{x,out:o,m:mm,n,..}) if o==out && mm==m && n==VOCAB_PAD => x, _=>panic!("unexpected terminal graph")};
    assert!(matches!(ops.last(),Some(Op::Add{a,c,..}) if *a==raw_logits && *c==logits), "expected post-mask logits");
    assert!(ops.iter().all(|op|!matches!(op,Op::Argmax{..})),"unexpected other Argmax");
    assert_eq!(store.idx[tokens].len(),m);
    assert!(prompt.len()<m, "prompt must leave continuation rows");
    println!("PHASE_START graph_commit"); let t=Instant::now();let cached=commit_model_weights(&store,&ops,&cache);let graph_commit=t.elapsed().as_secs_f64(); println!("PHASE_END graph_commit seconds={graph_commit:.6}");
    let scan=|values:&[zkie_core::common::field::Goldilocks], report:bool| -> Vec<u32> {
        assert_eq!(values.len(),m*VOCAB_PAD);
        let mut ids=Vec::with_capacity(m);
        for row in 0..m {
            let scores=&values[row*VOCAB_PAD..(row+1)*VOCAB_PAD]; let mut best=0usize; let mut second=i64::MIN;
            for col in 1..VOCAB {let val=to_i64(scores[col]);let top=to_i64(scores[best]); if val>top {second=top;best=col;} else if val>second {second=val;}}
            let mut full_best=0usize;
            for col in 1..VOCAB_PAD { if to_i64(scores[col])>to_i64(scores[full_best]) {full_best=col;} }
            assert_eq!(full_best,best,"post-mask padding changes legacy argmax row={row}");
            ids.push(best as u32);
            if report && best as u32 != reference[row] {let top=to_i64(scores[best]);let refscore=to_i64(scores[reference[row] as usize]);
                println!("FLOAT_REFERENCE_MISMATCH row={row} chosen={best} reference={} chosen_score={top} reference_score={refscore} top_margin={} chosen_minus_reference={}",reference[row],i128::from(top)-i128::from(second),i128::from(top)-i128::from(refscore));}
            if report && best as u32 != fixed[row] {let top=to_i64(scores[best]);let refscore=to_i64(scores[fixed[row] as usize]); println!("FIXED_REFERENCE_MISMATCH row={row} chosen={best} reference={} chosen_score={top} reference_score={refscore}",fixed[row]);}
        }
        ids
    };
    // The independent fixed reference is the candidate public output, never logits.
    // All acceptance checks use the actual post-mask tensor after this same prove forward.
    store.idx[out]=fixed.clone();
    let input_tokens=store.idx[tokens].clone();
    let whir=Whir::new_testing(5); let mut rng=XorShift64::new(0xD5EED);
    println!("PHASE_START graph_prove_including_forward");
    let t=Instant::now();
    let proof=prove_committed_shard_dag(&mut store,&ops,718,&whir,&cached,&mut rng,tokens,out);
    let graph_prove_with_forward=t.elapsed().as_secs_f64();
    println!("PHASE_END graph_prove_including_forward seconds={graph_prove_with_forward:.6}");
    assert_eq!(proof.tokens,input_tokens,"proof input statement changed");
    assert_eq!(proof.argmax_t,fixed,"proof output statement changed");
    println!("PHASE_START actual_logits_reference_checks");
    let ids=scan(store.get(logits),true);
    let float_matches=ids.iter().zip(&reference).filter(|(a,b)|a==b).count();
    let fixed_matches=ids.iter().zip(&fixed).filter(|(a,b)|a==b).count();
    let fixed_shift=verify_sequence_shift(&store.idx[tokens],&fixed,&prompt);
    let scan_shift=verify_sequence_shift(&store.idx[tokens],&ids,&prompt);
    let float_shift=verify_sequence_shift(&store.idx[tokens],&reference,&prompt);
    if fixed_matches!=m || !scan_shift || !fixed_shift { eprintln!("EXACT_INPUT_REVIEW_REQUIRED fixed_reference={fixed_matches}/{m} scan_shift={scan_shift} fixed_shift={fixed_shift}"); std::process::exit(2); }
    println!("PHASE_END actual_logits_reference_checks fixed_reference={fixed_matches}/{m} scan_shift={scan_shift} fixed_shift={fixed_shift} float_reference={float_matches}/{m} float_shift={float_shift}");
    println!("PHASE_START graph_verify"); let t=Instant::now();let bytes=bincode::serialize(&proof).unwrap(); let decoded: zkie_ops::compose::CommittedShardDagProof = match bincode::deserialize(&bytes) { Ok(p)=>p, Err(e)=>{eprintln!("GRAPH_VERIFY_FAIL stage=decode detail={e}");std::process::exit(4)} }; if !verify_committed_shard_dag(&store.owned_slices(),&ops,718,&whir,&decoded) {eprintln!("GRAPH_VERIFY_FAIL stage=underlying_verifier detail=unresolved");std::process::exit(5)};let graph_verify=t.elapsed().as_secs_f64(); println!("PHASE_END graph_verify seconds={graph_verify:.6} includes_serialization=true");
    println!("PHASE_START v2_component");
    let (v2_witness_prep,v2_commit,v2_prove,v2_verify)=match benchmark_forward_logits(store.get(logits),m,VOCAB_PAD,VOCAB,&ids) {
        Some(metrics)=>metrics,
        None=>{eprintln!("V2_RESULT verifier_or_prover=failed same_input_scan=completed float_reference={float_matches}/{m} requires_review=true");std::process::exit(3);}
    };
    println!("PHASE_END v2_component witness_prep={v2_witness_prep:.6} commit={v2_commit:.6} prove_includes_lookup_verify={v2_prove:.6} verify_includes_direct_logits_eval={v2_verify:.6}");
    let status=fs::read_to_string("/proc/self/status").unwrap_or_default();let rss=status.lines().find(|s|s.starts_with("VmHWM:")).unwrap_or("VmHWM unavailable"); let peak=status.lines().find(|s|s.starts_with("VmPeak:")).unwrap_or("VmPeak unavailable");
    println!("PRIVATE_BENCH rows={m} cols={VOCAB_PAD} score_tensor=post_mask_signed_field_mapped_i64 tie=first_index same_input_scan=verified v2_verify=pass float_reference={float_matches}/{m} fixed_reference={fixed_matches}/{m} fixed_sequence_shift={fixed_shift} scan_sequence_shift={scan_shift} float_sequence_shift={float_shift} v2_whir=testing-parameters graph_whir=mixed-existing-settings graph_commit={graph_commit:.6} graph_prove_includes_forward={graph_prove_with_forward:.6} graph_verify_includes_serialization={graph_verify:.6} v2_witness_prep={v2_witness_prep:.6} v2_commit={v2_commit:.6} v2_prove_includes_lookup_verify={v2_prove:.6} v2_verify_includes_direct_logits_eval={v2_verify:.6} wall={:.6} graph_proof_bytes={} v2_proof_bytes=undefined {rss} {peak}",start.elapsed().as_secs_f64(),bytes.len());
    if fixed_matches!=m || !scan_shift || !fixed_shift {eprintln!("REFERENCE_REVIEW_REQUIRED no subsequent case authorized");std::process::exit(2);}
}
