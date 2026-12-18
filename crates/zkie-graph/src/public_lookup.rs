//! Exact, transparent membership checking against a verifier-owned public table.
//!
//! This is not a cryptographic lookup argument: the verifier must independently
//! know the entire table and each integer input. It does not authenticate their
//! origins, select table versions, convert integers to fields, or define routing.

/// A table the caller has already authenticated and selected. Rows are exact
/// signed integer pairs; duplicate rows and multiple outputs per input are
/// allowed because this checks set membership, not function uniqueness.
pub struct TrustedPublicLookup<'a> {
    rows: &'a [(i64, i64)],
}

#[derive(Debug, PartialEq, Eq)]
pub enum LookupError {
    EmptyTable,
    EmptyInputs,
    LengthMismatch,
    NotMember { index: usize },
}

impl<'a> TrustedPublicLookup<'a> {
    /// Passing a table here does not establish that it is trusted; the
    /// verifier is responsible for selecting and authenticating it externally.
    pub fn new(rows: &'a [(i64, i64)]) -> Result<Self, LookupError> {
        if rows.is_empty() { return Err(LookupError::EmptyTable); }
        Ok(Self { rows })
    }

    /// Check every verifier-owned input against the corresponding claimed
    /// output. Exact length is mandatory; an empty batch is rejected so it
    /// cannot be confused with verification of an intended nonempty relation.
    /// For each input at least one identical `(input, output)` row must exist.
    /// This does not verify where the inputs came from or bind them to a proof.
    pub fn verify(&self, expected_inputs: &[i64], claimed_outputs: &[i64]) -> Result<(), LookupError> {
        if expected_inputs.is_empty() { return Err(LookupError::EmptyInputs); }
        if expected_inputs.len() != claimed_outputs.len() { return Err(LookupError::LengthMismatch); }
        for (index, (&input, &output)) in expected_inputs.iter().zip(claimed_outputs).enumerate() {
            if !self.rows.contains(&(input, output)) { return Err(LookupError::NotMember { index }); }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_every_exact_pair_and_rejects_shape_errors() {
        let rows=[(i64::MIN,7),(-2,4),(0,0),(2,4),(i64::MAX,9)];
        let table=TrustedPublicLookup::new(&rows).unwrap();
        assert_eq!(table.verify(&[i64::MIN,-2,2,i64::MAX],&[7,4,4,9]),Ok(()));
        assert_eq!(table.verify(&[-2,2],&[4,5]),Err(LookupError::NotMember{index:1}));
        assert_eq!(table.verify(&[-1],&[4]),Err(LookupError::NotMember{index:0}));
        assert_eq!(table.verify(&[2],&[]),Err(LookupError::LengthMismatch));
        assert_eq!(table.verify(&[2],&[4,4]),Err(LookupError::LengthMismatch));
        assert_eq!(table.verify(&[],&[]),Err(LookupError::EmptyInputs));
        assert!(matches!(TrustedPublicLookup::new(&[]),Err(LookupError::EmptyTable)));
    }
    #[test]
    fn duplicate_and_nonfunctional_rows_have_explicit_set_semantics() {
        let table=TrustedPublicLookup::new(&[(1,2),(1,2),(1,3)]).unwrap();
        assert_eq!(table.verify(&[1,1],&[2,3]),Ok(()));
        assert_eq!(table.verify(&[1],&[4]),Err(LookupError::NotMember{index:0}));
    }
    #[test]
    fn checked_public_addition_can_feed_exact_lookup_without_rounding() {
        let a=[-2_i64,0,2]; let b=[1_i64,0,1];
        let inputs: Vec<_>=a.iter().zip(b).map(|(a,b)|a.checked_add(b).unwrap()).collect();
        let table=TrustedPublicLookup::new(&[(-1,1),(0,0),(3,9)]).unwrap();
        assert_eq!(table.verify(&inputs,&[1,0,9]),Ok(()));
        assert_eq!(table.verify(&inputs,&[1,0,8]),Err(LookupError::NotMember{index:2}));
        assert_eq!(i64::MAX.checked_add(1),None);
    }
}

/// Indexed, verifier-owned public function. Each valid integer index has
/// exactly one output; padded storage entries are not automatically valid.
/// This transparent oracle is not a private-input lookup proof.
pub struct IndexedPublicTable<'a> {
    entries: &'a [i64],
    valid_len: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum IndexedLookupError {
    InvalidTableShape,
    EmptyQueries,
    LengthMismatch,
    InvalidIndex { query: usize },
    WrongValue { query: usize },
}

impl<'a> IndexedPublicTable<'a> {
    /// The caller authenticates the exact table, valid length and index
    /// encoding. A nonempty prefix is valid; the remaining rows are padding.
    pub fn new(entries: &'a [i64], valid_len: usize) -> Result<Self, IndexedLookupError> {
        if valid_len == 0 || valid_len > entries.len() { return Err(IndexedLookupError::InvalidTableShape); }
        Ok(Self { entries, valid_len })
    }

    /// Verify `outputs[i] == entries[indices[i]]` at every query. Repeated
    /// indices are allowed. Exact integer indices are verifier-owned; neither
    /// their origin nor a private proof is authenticated by this check.
    pub fn verify(&self, indices: &[usize], outputs: &[i64]) -> Result<(), IndexedLookupError> {
        if indices.is_empty() { return Err(IndexedLookupError::EmptyQueries); }
        if indices.len() != outputs.len() { return Err(IndexedLookupError::LengthMismatch); }
        for (query, (&index, &output)) in indices.iter().zip(outputs).enumerate() {
            if index >= self.valid_len { return Err(IndexedLookupError::InvalidIndex { query }); }
            if self.entries[index] != output { return Err(IndexedLookupError::WrongValue { query }); }
        }
        Ok(())
    }
}

#[cfg(test)]
mod indexed_tests {
    use super::*;
    #[test]
    fn unique_mapping_repeats_and_rejects_wrong_rows_or_padding() {
        let table=IndexedPublicTable::new(&[11,-4,7,99],3).unwrap();
        assert_eq!(table.verify(&[2,0,2,1],&[7,11,7,-4]),Ok(()));
        assert_eq!(table.verify(&[2,2],&[7,11]),Err(IndexedLookupError::WrongValue{query:1}));
        assert_eq!(table.verify(&[3],&[99]),Err(IndexedLookupError::InvalidIndex{query:0}));
        assert_eq!(table.verify(&[usize::MAX],&[0]),Err(IndexedLookupError::InvalidIndex{query:0}));
        assert_eq!(table.verify(&[1],&[]),Err(IndexedLookupError::LengthMismatch));
        assert_eq!(table.verify(&[],&[]),Err(IndexedLookupError::EmptyQueries));
        assert!(matches!(IndexedPublicTable::new(&[1],0),Err(IndexedLookupError::InvalidTableShape)));
        assert!(matches!(IndexedPublicTable::new(&[1],2),Err(IndexedLookupError::InvalidTableShape)));
    }
    #[test]
    fn trusted_table_rejects_outputs_from_same_shape_wrong_table() {
        let trusted=IndexedPublicTable::new(&[10,20,30,0],3).unwrap();
        let wrong=[10,21,30,0];
        let indices=[1,0,1];
        let wrong_outputs: Vec<_>=indices.iter().map(|&i|wrong[i]).collect();
        assert_eq!(trusted.verify(&indices,&wrong_outputs),Err(IndexedLookupError::WrongValue{query:0}));
        // Passing `wrong` as the trusted table would change the statement;
        // this oracle cannot authenticate table identity on its own.
    }
}
