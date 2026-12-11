//! Per-reader, backend-independent measurements. The observer retains the plan and byte counts;
//! backend tensor handles, mapped files, and workspaces remain owned by their provider.
use crate::checkpoint_codec::{
    CodecResidencyReport, LogicalReadMaterialization, LogicalWeightPlan, LogicalWeightReceipt,
    RegimeDemotion, ResidencyMode, TensorCodecSpec, WeightEncoding,
};
use crate::checkpoint_facts::{
    CheckpointWeightFacts, ExecutionRepresentation, NativeExecutionCapability,
};
use crate::{CheckpointReceiptScope, Error, Result};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

type CoefficientLayouts = BTreeMap<(usize, Option<usize>), (Vec<usize>, WeightEncoding, u64)>;

#[derive(Clone, Default)]
struct State {
    rows: BTreeMap<usize, (ExecutionRepresentation, u64)>,
    dense_layouts: BTreeMap<usize, (Vec<usize>, usize)>,
    coefficient_caches: CoefficientLayouts,
    slices: BTreeMap<usize, MatrixSlices>,
}
#[derive(Clone)]
struct MatrixSlices {
    rows: usize,
    cols: usize,
    count: usize,
    shared_scales: bool,
    measured: BTreeMap<usize, u64>,
}

pub struct CheckpointReadAccounting {
    plan: Arc<LogicalWeightPlan>,
    capability: NativeExecutionCapability,
    indices: HashMap<String, usize>,
    state: Mutex<State>,
}
impl std::fmt::Debug for CheckpointReadAccounting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheckpointReadAccounting")
            .field("mapping", &self.plan.mapping_id)
            .finish_non_exhaustive()
    }
}
impl CheckpointReadAccounting {
    pub fn new(
        plan: Arc<LogicalWeightPlan>,
        capability: NativeExecutionCapability,
        paths: &[PathBuf],
    ) -> Arc<Self> {
        CheckpointReceiptScope::share_reader(paths, plan, capability)
    }

    pub(crate) fn create(
        plan: Arc<LogicalWeightPlan>,
        capability: NativeExecutionCapability,
    ) -> Arc<Self> {
        let indices = plan
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.logical_key.clone(), i))
            .collect();
        Arc::new(Self {
            plan,
            capability,
            indices,
            state: Default::default(),
        })
    }
    pub(crate) fn same_plan(
        &self,
        plan: &LogicalWeightPlan,
        capability: &NativeExecutionCapability,
    ) -> bool {
        self.plan.as_ref() == plan && &self.capability == capability
    }
    pub fn capability(&self) -> &NativeExecutionCapability {
        &self.capability
    }

    fn index(&self, key: &str) -> Result<usize> {
        self.indices
            .get(key)
            .copied()
            .ok_or_else(|| Error::Msg(format!("unknown measured checkpoint row {key:?}")))
    }

    /// A matrix operator may additionally retain a decoded weight for a coefficient consumer.
    /// Account for both allocations while assigning the original bytes only to the native operand.
    pub fn record_coefficient_cache(
        &self,
        key: &str,
        first_row: Option<usize>,
        shape: &[usize],
        dtype: WeightEncoding,
        bytes: u64,
    ) -> Result<()> {
        let i = self.index(key)?;
        if !matches!(
            dtype,
            WeightEncoding::DenseF16
                | WeightEncoding::DenseBf16
                | WeightEncoding::DenseF32
                | WeightEncoding::DenseF64
        ) || shape
            .iter()
            .try_fold(dtype.element_bytes(), |n, &d| n.checked_mul(d as u64))
            != Some(bytes)
        {
            return Err(format!("{key}: inconsistent cached coefficient layout").into());
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .coefficient_caches
            .insert((i, first_row), (shape.to_vec(), dtype, bytes));
        Ok(())
    }

    /// Specify the requested dense compute width and unpadded logical geometry before materialization.
    /// This is an independent operator contract; the later measurement must agree with these bytes.
    pub fn declare_dense_layout(
        &self,
        key: &str,
        shape: &[usize],
        element_bytes: usize,
    ) -> Result<()> {
        let i = self.index(key)?;
        let row = &self.plan.tensors[i];
        if !matches!(element_bytes, 2 | 4 | 8) {
            return Err(format!("{key}: unsupported dense compute width {element_bytes}").into());
        }
        if shape != row.shape {
            let allowed = match &row.codec {
                TensorCodecSpec::Mxfp8 { stored_shape, .. } => {
                    shape.len() == 2
                        && crate::mxfp8_padded_shape([shape[0], shape[1]]) == *stored_shape
                }
                TensorCodecSpec::Nvfp4 { .. } => {
                    shape.len() == 2
                        && row.shape.len() == 2
                        && shape
                            .iter()
                            .zip(&row.shape)
                            .all(|(v, stored)| *v > 0 && v <= stored && stored - v < 16)
                }
                _ => false,
            };
            if !allowed {
                return Err(format!(
                    "{key}: dense shape {shape:?} disagrees with planned geometry {:?}",
                    row.shape
                )
                .into());
            }
        }
        let bytes = shape
            .iter()
            .try_fold(element_bytes, |n, &dim| n.checked_mul(dim))
            .ok_or_else(|| Error::Msg(format!("{key}: dense layout exceeds address space")))?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((old, width)) = state.dense_layouts.get(&i) {
            if old != shape || *width != element_bytes {
                return Err(format!("{key}: contradictory dense layout declarations").into());
            }
            return Ok(());
        }
        if state.rows.get(&i).is_some_and(|(r, n)| {
            *r == ExecutionRepresentation::DenseFallback && *n != bytes as u64
        }) {
            return Err(
                format!("{key}: declared layout contradicts an existing measurement").into(),
            );
        }
        state
            .dense_layouts
            .insert(i, (shape.to_vec(), element_bytes));
        Ok(())
    }

    /// Record the representation the constructed operator actually retains. A repeated read
    /// or evicted window replaces its own measurement and never increments the tensor count.
    pub fn record(&self, key: &str, repr: ExecutionRepresentation, bytes: u64) -> Result<()> {
        let i = self.index(key)?;
        let row = &self.plan.tensors[i];
        if repr == ExecutionRepresentation::NativePacked
            && row.residency.mode != ResidencyMode::Packed
        {
            return Err(format!("{key}: a dense plan cannot claim packed execution").into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((prev, n)) = state.rows.get(&i) {
            if *prev == repr && *n != bytes {
                return Err(
                    format!("{key}: {repr:?} residency {bytes} contradicts the first measurement of {n} bytes").into(),
                );
            }
            if row.residency.mode == ResidencyMode::Packed
                && *prev == ExecutionRepresentation::DenseFallback
                && repr == ExecutionRepresentation::NativePacked
            {
                // A subsequent read can re-stage the packed source. A constructed dense consumer
                // remains authoritative until its source pin/model is replaced.
                return Ok(());
            }
        }
        state.rows.insert(i, (repr, bytes));
        Ok(())
    }

    /// A stacked expert or fused projection may retain only some contiguous source matrices.
    /// Record one successful native construction. A reloaded expert replaces its previous measurement.
    pub fn record_matrix_slice(
        &self,
        key: &str,
        first: usize,
        rows: usize,
        cols: usize,
        resident_bytes: u64,
    ) -> Result<()> {
        self.record_slice(key, first, rows, cols, resident_bytes, false)
    }

    /// Record a view into a shared FP8 bank. The retained scalar operands are the same arrays
    /// for every active view; charge them once when producing the combined receipt.
    pub fn record_shared_matrix_slice(
        &self,
        key: &str,
        first: usize,
        rows: usize,
        cols: usize,
        resident_bytes: u64,
    ) -> Result<()> {
        self.record_slice(key, first, rows, cols, resident_bytes, true)
    }

    fn record_slice(
        &self,
        key: &str,
        first: usize,
        rows: usize,
        cols: usize,
        resident_bytes: u64,
        shared_scales: bool,
    ) -> Result<()> {
        let i = self.index(key)?;
        let row = &self.plan.tensors[i];
        if !matches!(
            row.codec,
            TensorCodecSpec::ScalarFp8 {
                full_precision_matrix_mult: false,
                ..
            }
        ) || !self.capability.executes_natively(row.codec_id)
            || row.transform.is_some()
        {
            return Err(format!("{key}: source does not admit native scalar matrix slices").into());
        }
        let payload = rows
            .checked_mul(cols)
            .filter(|n| *n != 0)
            .ok_or_else(|| Error::Msg(format!("{key}: invalid slice layout")))?;
        let count = usize::try_from(row.source_bytes)
            .ok()
            .filter(|n| n.is_multiple_of(payload))
            .map(|n| n / payload)
            .ok_or_else(|| Error::Msg(format!("{key}: invalid matrix partition")))?;
        if !first.is_multiple_of(rows) || first / rows >= count {
            return Err(format!("{key}: slice out of bounds").into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.rows.contains_key(&i) {
            return Err(format!(
                "{key}: a whole-matrix consumer already owns this projection layout"
            )
            .into());
        }
        let partition = state.slices.entry(i).or_insert_with(|| MatrixSlices {
            rows,
            cols,
            count,
            shared_scales,
            measured: BTreeMap::new(),
        });
        if partition.rows != rows
            || partition.cols != cols
            || partition.shared_scales != shared_scales
        {
            return Err(format!("{key}: incompatible projection slice widths").into());
        }
        partition.measured.insert(first, resident_bytes);
        Ok(())
    }

    pub fn materialized_bytes(&self, key: &str) -> Option<u64> {
        let i = self.indices.get(key)?;
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rows
            .get(i)
            .map(|(_, n)| *n)
    }

    fn receipt_for(plan: &LogicalWeightPlan, state: &State) -> LogicalWeightReceipt {
        let mut cells: BTreeMap<_, CodecResidencyReport> = BTreeMap::new();
        let mut owners = BTreeMap::new();
        let mut demotions = Vec::new();
        for (&i, &(representation, bytes)) in &state.rows {
            let t = &plan.tensors[i];
            let id = (t.codec_id, representation);
            owners.insert(t.physical_key.as_str(), id);
            let report = cells.entry(id).or_insert(CodecResidencyReport {
                codec_id: t.codec_id,
                representation,
                tensor_count: 0,
                source_bytes: 0,
                resident_bytes: 0,
            });
            report.tensor_count += 1;
            report.resident_bytes = report.resident_bytes.saturating_add(bytes);
            report.source_bytes = report.source_bytes.saturating_add(t.source_bytes);
            if t.residency.mode == ResidencyMode::Packed
                && representation == ExecutionRepresentation::DenseFallback
            {
                demotions.push(RegimeDemotion {
                    logical_key: t.logical_key.clone(),
                    codec_id: t.codec_id,
                    resident_bytes: bytes,
                });
            }
        }
        for c in &plan.companions {
            if let Some(cell) = owners
                .get(c.owner_physical_key.as_str())
                .and_then(|id| cells.get_mut(id))
            {
                cell.source_bytes = cell.source_bytes.saturating_add(c.source_bytes);
            }
        }
        let count = state.rows.len();
        let materialization = if count == 0 {
            LogicalReadMaterialization::Deferred
        } else if count == plan.tensors.len() {
            LogicalReadMaterialization::Materialized
        } else {
            LogicalReadMaterialization::Partial
        };
        LogicalWeightReceipt {
            mapping_id: plan.mapping_id,
            tensor_count: count,
            source_bytes: cells.values().map(|c| c.source_bytes).sum(),
            materialization,
            residency: cells.into_values().collect(),
            demotions,
        }
    }

    fn resolved<'a>(
        &'a self,
        state: &'a State,
    ) -> (
        std::borrow::Cow<'a, LogicalWeightPlan>,
        std::borrow::Cow<'a, State>,
    ) {
        use std::borrow::Cow;
        let mut plan = Cow::Borrowed(self.plan.as_ref());
        let mut measured = Cow::Borrowed(state);
        for (&i, p) in &state.slices {
            let original = &self.plan.tensors[i];
            let plan = plan.to_mut();
            let mut shared_scale_bytes = 0u64;
            for c in &mut plan.companions {
                if c.owner_physical_key == original.physical_key
                    && matches!(
                        c.role,
                        crate::checkpoint_codec::CompanionRole::WeightScale
                            | crate::checkpoint_codec::CompanionRole::InputScale
                    )
                {
                    c.resident_bytes = if p.shared_scales {
                        shared_scale_bytes += 4;
                        4
                    } else {
                        4 * p.count as u64
                    };
                }
            }
            for slice in 0..p.count {
                let first = slice * p.rows;
                let mut child = original.clone();
                child.logical_key =
                    format!("{}[{}..{}]", original.logical_key, first, first + p.rows);
                child.source_bytes = (p.rows * p.cols) as u64;
                child.shape = vec![p.rows, p.cols];
                child.residency.mode = ResidencyMode::Packed;
                child.residency.resident_bytes = child.source_bytes;
                let n = if slice == 0 {
                    plan.tensors[i] = child;
                    i
                } else {
                    let n = plan.tensors.len();
                    plan.tensors.push(child);
                    n
                };
                if let Some(&bytes) = p.measured.get(&first) {
                    let bytes = if p.measured.first_key_value().map(|(key, _)| *key) == Some(first)
                    {
                        bytes
                    } else {
                        bytes.saturating_sub(shared_scale_bytes)
                    };
                    measured
                        .to_mut()
                        .rows
                        .insert(n, (ExecutionRepresentation::NativePacked, bytes));
                }
            }
        }
        for (&(i, first), (shape, dtype, bytes)) in &state.coefficient_caches {
            let mut child = self.plan.tensors[i].clone();
            child.logical_key = match first {
                Some(row) => format!("{}[{row}]::coefficients", child.logical_key),
                None => format!("{}::coefficients", child.logical_key),
            };
            child.physical_key = child.logical_key.clone();
            child.shape = shape.clone();
            child.source_bytes = 0;
            child.resident_encoding = *dtype;
            child.transform = None;
            child.residency.mode = ResidencyMode::Dense;
            child.residency.resident_bytes = *bytes;
            let n = plan.tensors.len();
            plan.to_mut().tensors.push(child);
            measured
                .to_mut()
                .rows
                .insert(n, (ExecutionRepresentation::DenseFallback, *bytes));
        }
        (plan, measured)
    }

    /// Measured source-native projection operands for a text provider's load report. Resolve
    /// aliased reads and expert views exactly as the checkpoint receipt does, including shared
    /// scales. Unread rows and floating coefficient caches have no native operator to report.
    pub fn native_projection_report(&self) -> Vec<core_llm::ProjectionReport> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (plan, measured) = self.resolved(&state);
        let mut kinds = BTreeMap::new();
        for (&index, &(representation, bytes)) in &measured.rows {
            if representation != ExecutionRepresentation::NativePacked {
                continue;
            }
            let row = &plan.tensors[index];
            let kind = match &row.codec {
                TensorCodecSpec::ScalarFp8 { .. } if row.encoding == WeightEncoding::Fp8E5M2 => {
                    "fp8_e5m2"
                }
                TensorCodecSpec::ScalarFp8 { .. } => "fp8_e4m3",
                TensorCodecSpec::WeightOnly {
                    nf4_source: None, ..
                } => "fp8_e4m3_rowwise_w8a16",
                TensorCodecSpec::WeightOnly {
                    nf4_source: Some(_),
                    ..
                } => "bitsandbytes_nf4",
                TensorCodecSpec::RowwiseFp8 { .. } => "fp8_e4m3_rowwise",
                TensorCodecSpec::Mxfp8 { .. } => "mxfp8",
                TensorCodecSpec::ConvRotInt8 { .. } => "convrot_int8",
                TensorCodecSpec::Nvfp4 { .. } => "nvfp4",
                _ => continue,
            };
            let report = kinds
                .entry(kind)
                .or_insert_with(|| core_llm::ProjectionReport {
                    kind: kind.to_owned(),
                    ..Default::default()
                });
            report.count += 1;
            report.params += row.shape.iter().map(|&d| d as u64).product::<u64>();
            report.resident_bytes += bytes;
        }
        kinds.into_values().collect()
    }

    pub fn receipt(&self) -> LogicalWeightReceipt {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (plan, measured) = self.resolved(&state);
        Self::receipt_for(&plan, &measured)
    }

    pub fn facts(&self) -> Result<CheckpointWeightFacts> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (mut plan, measured) = self.resolved(&state);
        if !state.dense_layouts.is_empty() {
            Self::apply_dense_layouts(plan.to_mut(), &state);
        }
        let receipt = Self::receipt_for(&plan, &measured);
        CheckpointWeightFacts::new(plan.as_ref(), self.capability.clone(), receipt)
            .map_err(|e| Error::Msg(e.to_string()))
    }
    fn apply_dense_layouts(plan: &mut LogicalWeightPlan, state: &State) {
        for (&i, (shape, width)) in &state.dense_layouts {
            let row = &mut plan.tensors[i];
            row.shape = shape.clone();
            row.resident_encoding = match width {
                2 if row.resident_encoding == WeightEncoding::DenseF16 => WeightEncoding::DenseF16,
                2 => WeightEncoding::DenseBf16,
                4 => WeightEncoding::DenseF32,
                8 => WeightEncoding::DenseF64,
                _ => unreachable!("validated dense width"),
            };
            if row.residency.mode == ResidencyMode::Dense {
                row.residency.resident_bytes =
                    shape.iter().fold(*width as u64, |n, &d| n * d as u64);
            }
        }
    }

    /// Several component views may cover one mapped shard set. Preserve every measured row and
    /// attribute each physical payload to its source exactly once, even across overlapping views.
    pub(crate) fn combined(readers: &[Arc<Self>]) -> Result<CheckpointWeightFacts> {
        let first = readers
            .first()
            .ok_or_else(|| Error::Msg("empty checkpoint reader set".into()))?;
        if readers.len() == 1 {
            return first.facts();
        }
        let mut plan = LogicalWeightPlan {
            mapping_id: first.plan.mapping_id,
            tensors: Vec::new(),
            companions: Vec::new(),
            source_bytes: 0,
        };
        let mut measured = State::default();
        let mut indices = BTreeMap::new();
        let mut companions = BTreeMap::new();
        let mut source_bytes = BTreeMap::new();
        let mut capability = std::collections::BTreeSet::new();
        for reader in readers {
            capability.extend(reader.capability.native_codec_ids());
            let state = reader.state.lock().unwrap_or_else(|e| e.into_inner());
            let (mut view, cells) = reader.resolved(&state);
            Self::apply_dense_layouts(view.to_mut(), &state);
            if view.mapping_id != plan.mapping_id {
                plan.mapping_id = "combined-source-views-v1";
            }
            let mut sizes = BTreeMap::new();
            for (i, row) in view.tensors.iter().enumerate() {
                *sizes.entry(row.physical_key.clone()).or_insert(0u64) += row.source_bytes;
                let key = (row.logical_key.clone(), row.physical_key.clone());
                let measurement = cells.rows.get(&i).copied();
                let dest = *indices.entry(key).or_insert_with(|| {
                    let n = plan.tensors.len();
                    plan.tensors.push(row.clone());
                    n
                });
                if let Some(value) = measurement {
                    if let Some(previous) = measured.rows.insert(dest, value) {
                        if previous != value {
                            return Err(format!(
                                "{}: incompatible measured views of a shared source row",
                                row.logical_key
                            )
                            .into());
                        }
                    }
                    plan.tensors[dest] = row.clone();
                }
            }
            for (name, size) in sizes {
                let previous = source_bytes.insert(name, size);
                if previous.is_some_and(|n| n != size) {
                    return Err("inconsistent physical sizes across component views".into());
                }
            }
            for companion in &view.companions {
                let current = companions
                    .entry(companion.physical_key.clone())
                    .or_insert_with(|| companion.clone());
                if current.source_bytes != companion.source_bytes
                    || current.owner_physical_key != companion.owner_physical_key
                {
                    return Err("inconsistent physical companion across component views".into());
                }
                current.resident_bytes = current.resident_bytes.max(companion.resident_bytes);
            }
        }
        // The original compiler assigns source bytes to one logical child in a split. Preserve
        // that ownership if it exists. Slice partitions sum to the original physical size.
        let mut assigned = BTreeMap::new();
        for row in &mut plan.tensors {
            let used = assigned.entry(row.physical_key.clone()).or_insert(0u64);
            row.source_bytes = row
                .source_bytes
                .min(source_bytes[&row.physical_key] - *used);
            *used += row.source_bytes;
        }
        plan.companions = companions.into_values().collect();
        plan.source_bytes = source_bytes.values().sum::<u64>()
            + plan.companions.iter().map(|c| c.source_bytes).sum::<u64>();
        let receipt = Self::receipt_for(&plan, &measured);
        CheckpointWeightFacts::new(&plan, NativeExecutionCapability::new(capability), receipt)
            .map_err(|e| Error::Msg(e.to_string()))
    }
}
