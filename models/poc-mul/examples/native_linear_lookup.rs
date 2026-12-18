//! Exact-grid transparent public POC; WHIR parameters are test-only.
use zkie_poc_mul::native_linear_lookup::{NativeLinearLookup,Output,Statement};
use zkie_core::pcs::whir::Parameters;
use zkie_engine::benchmark::{run,CommitmentMode};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let weights=(0..256).map(|i|(i%8) as f64/4.0).collect::<Vec<_>>();
 let input=(0..256).map(|i|((i+1)%8) as f64/4.0).collect::<Vec<_>>();
 let model=NativeLinearLookup::new(params,weights)?.with_node_logs(std::env::args().any(|x|x=="--node-logs"));
 let middle=(0..256).map(|i|input[i]+(i%8) as f64/4.0).collect::<Vec<_>>();
 let output=Output{values:middle.iter().map(|x|x*x).collect(),middle};
 let b=run(&model,&input,&Statement{input:input.clone(),output:output.clone()},CommitmentMode::Fresh).map_err(|_|"benchmark")?;
 if b.standalone_output!=output||b.proved_output!=output{return Err("output mismatch".into());}
 println!("verified=true samples=256 whir_security_bits=32 public_lookup=true quantization=exact_quarter");
 println!("commit_s={:.6} standalone_inference_s={:.6} proving_excluding_inference_s={:.6} verification_s={:.6}",b.commitment.as_secs_f64(),b.standalone_inference.as_secs_f64(),b.proving_excluding_inference.as_secs_f64(),b.verification.as_secs_f64());
 println!("prove_inference_s={:.6} native_calls={} (one standalone plus one inside prove)",b.inference_inside_prove.as_secs_f64(),model.native_calls());
 Ok(())
}
