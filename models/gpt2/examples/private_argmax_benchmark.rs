//! Private benchmark overlay. Not an end-to-end V2 model verifier.
//! The legacy graph excludes its final Argmax; V2 verifies that operation
//! against the actual forward logits via a direct verifier-side evaluation.
use std::{fs, path::Path, time::Instant};
use zkie_core::{common::{field::XorShift64, fixed_point::to_i64}, pcs::whir::Whir};
use zkie_models_gpt2::build_gpt2;
use zkie_ops::{argmax_v2_combined_testonly::benchmark_forward_logits, compose::{benchmark_forward_only,commit_model_weights,prove_committed_shard_dag,verify_committed_shard_dag_bytes,verify_sequence_shift,Op,Store}};

const VOCAB: usize = 50257;
const VOCAB_PAD: usize = 65536;

fn main() {
    let start=Instant::now();
    let m:usize=std::env::var("GPT2_SEQ").expect("GPT2_SEQ required").parse().unwrap();
    assert!(m==16 || m==512);
    let dir=std::env::var("GPT2_BENCH_DIR").expect("GPT2_BENCH_DIR required");
    let refpath=std::env::var("GPT2_FLOAT_REFERENCE").expect("GPT2_FLOAT_REFERENCE required");
    let prompt_path=std::env::var("GPT2_PROMPT").expect("GPT2_PROMPT required");
    let prompt_raw=fs::read(prompt_path).expect("independent prompt");
    assert!(!prompt_raw.is_empty() && prompt_raw.len()%4==0);
    let prompt:Vec<u32>=prompt_raw.chunks_exact(4).map(|c|u32::from_le_bytes(c.try_into().unwrap())).collect();
    let cache=std::env::var("GPT2_COMMIT_CACHE").expect("GPT2_COMMIT_CACHE required");
    assert!(Path::new(&cache).is_absolute() && Path::new(&cache).is_dir());
    assert_eq!(fs::read_dir(&cache).unwrap().count(),0,"cache must be fresh and empty");
    let raw=fs::read(refpath).expect("reference"); assert_eq!(raw.len(),m*4);
    let reference:Vec<u32>=raw.chunks_exact(4).map(|c|u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(reference.iter().all(|&id| (id as usize)<VOCAB));
    let mut store=Store::new(); let mut ops=Vec::new();
    let (_,raw_logits,tokens,out)=build_gpt2(&mut store,&mut ops,&dir,m,16);
    let logits = match ops.pop() {Some(Op::Argmax{x,out:o,m:mm,n,..}) if o==out && mm==m && n==VOCAB_PAD => x, _=>panic!("unexpected terminal graph")};
    assert!(matches!(ops.last(),Some(Op::Add{a,c,..}) if *a==raw_logits && *c==logits), "expected post-mask logits");
    assert!(ops.iter().all(|op|!matches!(op,Op::Argmax{..})),"unexpected other Argmax");
    assert_eq!(store.idx[tokens].len(),m);
    assert!(prompt.len()<m, "prompt must leave continuation rows");
    let t=Instant::now();let cached=commit_model_weights(&store,&ops,&cache);let graph_commit=t.elapsed().as_secs_f64();
    let t=Instant::now();benchmark_forward_only(&mut store,&ops);let forward=t.elapsed().as_secs_f64();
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
        }
        ids
    };
    let ids=scan(store.get(logits),true); store.idx[out]=ids.clone();
    let float_matches=ids.iter().zip(&reference).filter(|(a,b)|a==b).count();
    let scan_shift=verify_sequence_shift(&store.idx[tokens],&ids,&prompt);
    let float_shift=verify_sequence_shift(&store.idx[tokens],&reference,&prompt);
    let whir=Whir::new_testing(19); let mut rng=XorShift64::new(0xBEEF);
    let t=Instant::now();let proof=prove_committed_shard_dag(&mut store,&ops,176,&whir,&cached,&mut rng,tokens,out);let graph_prove_with_forward=t.elapsed().as_secs_f64();
    assert_eq!(scan(store.get(logits),false),ids,"forward replay changed signed scan IDs");
    let t=Instant::now();let bytes=bincode::serialize(&proof).unwrap();assert!(verify_committed_shard_dag_bytes(&bytes,&store.owned_slices(),&ops,176,&whir));let graph_verify=t.elapsed().as_secs_f64();
    let (v2_witness_prep,v2_commit,v2_prove,v2_verify)=match benchmark_forward_logits(store.get(logits),m,VOCAB_PAD,VOCAB,&ids) {
        Some(metrics)=>metrics,
        None=>{eprintln!("V2_RESULT verifier_or_prover=failed same_input_scan=completed float_reference={float_matches}/{m} requires_review=true");std::process::exit(3);}
    };
    let status=fs::read_to_string("/proc/self/status").unwrap_or_default();let rss=status.lines().find(|s|s.starts_with("VmHWM:")).unwrap_or("VmHWM unavailable");
    println!("PRIVATE_BENCH rows={m} cols={VOCAB_PAD} score_tensor=post_mask_signed_field_mapped_i64 tie=first_index same_input_scan=verified v2_verify=pass float_reference={float_matches}/{m} fixed_reference=not_available scan_sequence_shift={scan_shift} float_sequence_shift={float_shift} v2_whir=testing-parameters graph_whir=mixed-existing-settings graph_commit={graph_commit:.6} forward={forward:.6} graph_prove_includes_forward={graph_prove_with_forward:.6} graph_verify_includes_serialization={graph_verify:.6} v2_witness_prep={v2_witness_prep:.6} v2_commit={v2_commit:.6} v2_prove_includes_lookup_verify={v2_prove:.6} v2_verify_includes_direct_logits_eval={v2_verify:.6} wall={:.6} graph_proof_bytes={} v2_proof_bytes=undefined {rss}",start.elapsed().as_secs_f64(),bytes.len());
    if float_matches!=m || !scan_shift || !float_shift {eprintln!("REFERENCE_REVIEW_REQUIRED no subsequent case authorized");std::process::exit(2);}
}
