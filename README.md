# COMPLETE SIMULATION FLOW ANALYSIS - ULTRA DETAILED DRY RUN

## Table of Contents
1. [Initialization Phase](#initialization-phase)
2. [Abstraction File Parsing](#abstraction-file-parsing)
3. [Device Group Construction](#device-group-construction)
4. [Workload File Parsing](#workload-file-parsing)
5. [NCCL Group Initialization](#nccl-group-initialization)
6. [Simulation Execution - Event Driven Model](#simulation-execution)
7. [Forward Pass Execution](#forward-pass-execution)
8. [Backward Pass Execution](#backward-pass-execution)
9. [What SHOULD Happen (Correct Behavior)](#correct-behavior)
10. [What IS Happening (Actual Behavior)](#actual-behavior)
11. [Root Cause Analysis](#root-cause-analysis)

---

## 1. INITIALIZATION PHASE

### Entry Point: `main()` in AstraSimNetwork.cc (line 363)

```cpp
int main(int argc, char *argv[]) {
  // Step 1: Initialize logging
  MockNcclLog::set_log_name("SimAI.log");
  MockNcclLog* NcclLog = MockNcclLog::getInstance();
  
  // Step 2: Parse command line arguments
  struct user_param user_param;
  user_param_prase(argc, argv, &user_param);
  
  // Result after parsing with our command:
  // user_param.thread = 8
  // user_param.workload_dir = "./example/workload"
  // user_param.abstraction_file = "abstraction.txt"
  // user_param.network_topo = "./8gpu_nvswitch_topology.txt"
  // user_param.network_conf = "./working_config.conf"
```

**Log Output:**
```
Starting heterogeneous device groups test...
Parsing abstraction file: abstraction.txt
```

---

## 2. ABSTRACTION FILE PARSING

### File: `abstraction.txt`
```
0,1,2    0    1    75    1    16    3
3        2    1    50    2    8     1
4        1    2    5     1    16    1
5,6,7    3    2    30    2    8     3
```

### Function: `read_mapping_file()` in DeviceGroups.cc (line 41)

```cpp
std::vector<Rank2DG> read_mapping_file(const std::string& filename) {
    std::vector<Rank2DG> assignments;
    std::ifstream file(filename);
    
    // Line 1: "0,1,2    0    1    75    1    16    3"
    // Calls read_line() which parses:
    std::string line;
    while (std::getline(file, line)) {
        Rank2DG assignment = read_line(line);
        assignments.push_back(assignment);
    }
}
```

### Detailed Parsing of Each Line:

**Line 1:** `0,1,2    0    1    75    1    16    3`
```cpp
Rank2DG {
    global_ranks = [0, 1, 2]           // parse_rank_list("0,1,2")
    device_group_num = 0
    pp_stage = 1
    layers = 75                         // Total layers for this group
    dp_stage = 1
    batch_size = 16
    tp_size = 3
}
```

**Line 2:** `3        2    1    50    2    8     1`
```cpp
Rank2DG {
    global_ranks = [3]
    device_group_num = 2
    pp_stage = 1
    layers = 50
    dp_stage = 2
    batch_size = 8
    tp_size = 1
}
```

**Line 3:** `4        1    2    5     1    16    1`
```cpp
Rank2DG {
    global_ranks = [4]
    device_group_num = 1
    pp_stage = 2
    layers = 5
    dp_stage = 1
    batch_size = 16
    tp_size = 1
}
```

**Line 4:** `5,6,7    3    2    30    2    8     3`
```cpp
Rank2DG {
    global_ranks = [5, 6, 7]
    device_group_num = 3
    pp_stage = 2
    layers = 30
    dp_stage = 2
    batch_size = 8
    tp_size = 3
}
```

**Log Output:**
```
Read 4 assignments from abstraction.txt
```

---

## 3. DEVICE GROUP CONSTRUCTION

### Function: `build_device_groups()` in DeviceGroups.cc (line 68)

This function calculates the actual layer ranges for each device group based on `dp_stage` and `pp_stage`.

### Step-by-Step Calculation:

**Step 1: Build `dp_to_pp_layers` map**
```cpp
std::map<int, std::map<int, int>> dp_to_pp_layers;
// After processing all assignments:
dp_to_pp_layers = {
    1: {  // DP stage 1
        1: 75,  // PP stage 1 has 75 layers (from ranks 0,1,2)
        2: 5    // PP stage 2 has 5 layers (from rank 4)
    },
    2: {  // DP stage 2
        1: 50,  // PP stage 1 has 50 layers (from rank 3)
        2: 30   // PP stage 2 has 30 layers (from ranks 5,6,7)
    }
}
```

**Step 2: Build `dp_to_pp_offset` map (cumulative layer offsets)**
```cpp
std::map<int, std::map<int, int>> dp_to_pp_offset;
// For DP stage 1:
//   PP stage 1 offset = 0 (no layers before it)
//   PP stage 2 offset = 75 (75 layers from PP stage 1)
// For DP stage 2:
//   PP stage 1 offset = 0
//   PP stage 2 offset = 50 (50 layers from PP stage 1)

dp_to_pp_offset = {
    1: { 1: 0, 2: 75 },
    2: { 1: 0, 2: 50 }
}
```

**Step 3: Calculate layer ranges for each device group**

**Device Group 0** (ranks 0,1,2):
```cpp
DeviceGroup {
    id = 0
    tp_size = 3
    pp_stage = 1
    dp_stage = 1
    
    // Calculation:
    offset_before_this_pp = dp_to_pp_offset[1][1] = 0
    start_layer = 1 + 0 = 1
    end_layer = 1 + 75 - 1 = 75
    total_layers = 75
    
    assigned_layers = LayerRange{1, 75, 75}
    ranks = [0, 1, 2]
    workload_path = "./example/workload/workload_dg0.txt"
}
```

**Device Group 1** (rank 4):
```cpp
DeviceGroup {
    id = 1
    tp_size = 1
    pp_stage = 2
    dp_stage = 1
    
    // Calculation:
    offset_before_this_pp = dp_to_pp_offset[1][2] = 75
    start_layer = 1 + 75 = 76
    end_layer = 76 + 5 - 1 = 80
    total_layers = 5
    
    assigned_layers = LayerRange{76, 80, 5}
    ranks = [4]
    workload_path = "./example/workload/workload_dg1.txt"
}
```

**Device Group 2** (rank 3):
```cpp
DeviceGroup {
    id = 2
    tp_size = 1
    pp_stage = 1
    dp_stage = 2
    
    // Calculation:
    offset_before_this_pp = dp_to_pp_offset[2][1] = 0
    start_layer = 1 + 0 = 1
    end_layer = 1 + 50 - 1 = 50
    total_layers = 50
    
    assigned_layers = LayerRange{1, 50, 50}
    ranks = [3]
    workload_path = "./example/workload/workload_dg2.txt"
}
```

**Device Group 3** (ranks 5,6,7):
```cpp
DeviceGroup {
    id = 3
    tp_size = 3
    pp_stage = 2
    dp_stage = 2
    
    // Calculation:
    offset_before_this_pp = dp_to_pp_offset[2][2] = 50
    start_layer = 1 + 50 = 51
    end_layer = 51 + 30 - 1 = 80
    total_layers = 30
    
    assigned_layers = LayerRange{51, 80, 30}
    ranks = [5, 6, 7]
    workload_path = "./example/workload/workload_dg3.txt"
}
```

**Log Output:**
```
=== Created Device Groups ===
Device Group 0:
  Ranks: [0, 1, 2]
  TP Size: 3
  PP Stage: 1
  DP Stage: 1
  Layer Range: [1-75]
  Workload: ./example/workload/workload_dg0.txt

Device Group 1:
  Ranks: [4]
  TP Size: 1
  PP Stage: 2
  DP Stage: 1
  Layer Range: [76-80]
  Workload: ./example/workload/workload_dg1.txt

Device Group 2:
  Ranks: [3]
  TP Size: 1
  PP Stage: 1
  DP Stage: 2
  Layer Range: [1-50]
  Workload: ./example/workload/workload_dg2.txt

Device Group 3:
  Ranks: [5, 6, 7]
  TP Size: 3
  PP Stage: 2
  DP Stage: 2
  Layer Range: [51-80]
  Workload: ./example/workload/workload_dg3.txt
```

---

## 4. TP AND DP GROUP CONSTRUCTION

### Function: `build_tp_groups_impl()` in DeviceGroupsToNccl.cc (line 28)

**Creates 4 TP Groups** (one per device group):

```cpp
TP Group 0:
  GroupInfo {
    group_index = 0
    type = TP
    nNodes = 3
    nRanks = 3
    Ranks = [0, 1, 2]
    NVSwitchs = []
    layer_start = -1
    layer_end = -1
    lcm_chunk_factor = 1
  }

TP Group 1:
  GroupInfo {
    group_index = 1
    type = TP
    nRanks = 1
    Ranks = [4]
  }

TP Group 2:
  GroupInfo {
    group_index = 2
    type = TP
    nRanks = 1
    Ranks = [3]
  }

TP Group 3:
  GroupInfo {
    group_index = 3
    type = TP
    nRanks = 3
    Ranks = [5, 6, 7]
  }
```

### Function: `build_dp_groups_impl()` in DeviceGroupsToNccl.cc (line 68)

**Uses Sweep-Line Algorithm to find overlapping layer segments:**

**Step 1: Collect boundary points from all device groups**
```cpp
Layer ranges:
  DG0: [1-75]   → points: 1, 76
  DG1: [76-80]  → points: 76, 81
  DG2: [1-50]   → points: 1, 51
  DG3: [51-80]  → points: 51, 81

All points: [1, 76, 76, 81, 1, 51, 51, 81]
Sorted: [1, 1, 51, 51, 76, 76, 81, 81]
Unique: [1, 51, 76, 81]
```

**Step 2: Create segments and find which DGs cover each segment**

**Segment [1-50]:**
```cpp
seg_start = 1, seg_end = 50
Covering DGs: DG0 ([1-75] covers [1-50]), DG2 ([1-50] covers [1-50])
participant_dgs = [0, 2]
participant_tp_sizes = [3, 1]
lcm_chunk_factor = LCM(3, 1) = 3
ranks = [0, 1, 2, 3]  // Union of DG0 and DG2 ranks

DP Group 4:  // This is the FIRST DP group created (all_group_idx starts at 4 after 4 TP groups)
  GroupInfo {
    group_index = 4
    type = DP
    nRanks = 4
    Ranks = [0, 1, 2, 3]
    layer_start = 1
    layer_end = 50
    lcm_chunk_factor = 3
    participant_tp_sizes = [3, 1]
  }
```

**Segment [51-75]:**
```cpp
seg_start = 51, seg_end = 75
Covering DGs: DG0 ([1-75] covers [51-75]), DG3 ([51-80] covers [51-75])
participant_dgs = [0, 3]
participant_tp_sizes = [3, 3]
lcm_chunk_factor = LCM(3, 3) = 3
ranks = [0, 1, 2, 5, 6, 7]

DP Group 5:
  GroupInfo {
    group_index = 5
    type = DP
    nRanks = 6
    Ranks = [0, 1, 2, 5, 6, 7]
    layer_start = 51
    layer_end = 75
    lcm_chunk_factor = 3
    participant_tp_sizes = [3, 3]
  }
```

**Segment [76-80]:**
```cpp
seg_start = 76, seg_end = 80
Covering DGs: DG1 ([76-80] covers [76-80]), DG3 ([51-80] covers [76-80])
participant_dgs = [1, 3]
participant_tp_sizes = [1, 3]
lcm_chunk_factor = LCM(1, 3) = 3
ranks = [4, 5, 6, 7]

DP Group 6:
  GroupInfo {
    group_index = 6
    type = DP
    nRanks = 4
    Ranks = [4, 5, 6, 7]
    layer_start = 76
    layer_end = 80
    lcm_chunk_factor = 3
    participant_tp_sizes = [1, 3]
  }
```

**Log Output:**
```
Created TP Group 0 with ranks: [0, 1, 2]
Created TP Group 1 with ranks: [4]
Created TP Group 2 with ranks: [3]
Created TP Group 3 with ranks: [5, 6, 7]
Created DP Group 0 for layers [1-50] with ranks: [0, 1, 2, 3] from DGs: [0, 2] LCM=3 TP_sizes=[3, 1]
Created DP Group 1 for layers [51-75] with ranks: [0, 1, 2, 5, 6, 7] from DGs: [0, 3] LCM=3 TP_sizes=[3, 3]
Created DP Group 2 for layers [76-80] with ranks: [4, 5, 6, 7] from DGs: [1, 3] LCM=3 TP_sizes=[1, 3]
Create 4 TP groups and 3 DP groups
```

---

## 5. WORKLOAD FILE PARSING

### For Each Rank, the Correct Workload File is Loaded:

**Rank 0** → `workload_dg0.txt` (75 layers: layer1-layer75)
**Rank 1** → `workload_dg0.txt` (75 layers: layer1-layer75)
**Rank 2** → `workload_dg0.txt` (75 layers: layer1-layer75)
**Rank 3** → `workload_dg2.txt` (50 layers: layer1-layer50)
**Rank 4** → `workload_dg1.txt` (5 layers: layer76-layer80)
**Rank 5** → `workload_dg3.txt` (30 layers: layer51-layer80)
**Rank 6** → `workload_dg3.txt` (30 layers: layer51-layer80)
**Rank 7** → `workload_dg3.txt` (30 layers: layer51-layer80)

### Sys Constructor Creates Workload Object (Sys.cc line 306):

```cpp
workload = new Workload(
    run_name,
    this,  // generator = Sys*
    my_workload,  // Path to workload file
    num_passes,
    total_stat_rows,
    stat_row,
    path,
    this->seprate_log);
```

### Workload Constructor (Workload.cc line ~1146):

```cpp
Workload::Workload(...) {
    // Initialize state
    this->index = 0;
    this->current_state = LoopState::Forward_Pass;
    this->collective_issued = false;
    this->delay_loaded = false;
    this->checkpoint_initiated = false;
    this->pass_counter = 0;
    
    // Open and parse workload file
    std::ifstream inFile;
    inFile.open(name);  // e.g., "./example/workload/workload_dg0.txt"
    
    // Parse first line to determine parallelism policy
    std::string firstline;
    std::getline(inFile, firstline);
    // firstline = "HYBRID_TRANSFORMER_FWD_IN_BCKWD	model_parallel_NPU_group: 3 checkpoints: 0 checkpoint_initiates: 0"
    
    std::istringstream iss(firstline);
    std::string token;
    std::vector<std::string> tokens;
    while (iss >> token) {
        tokens.push_back(token);
    }
    
    // tokens[0] = "HYBRID_TRANSFORMER_FWD_IN_BCKWD"
    // tokens[1] = "model_parallel_NPU_group:"
    // tokens[2] = "3"
    // tokens[3] = "checkpoints:"
    // tokens[4] = "0"
    // tokens[5] = "checkpoint_initiates:"
    // tokens[6] = "0"
    
    parallelismPolicy = decode_parallelsim(tokens[0]);
    // Returns: ParallelismPolicy::TransformerFwdInBckwd
    
    // Extract model_parallel_NPU_group (TP size)
    for (size_t i = 1; i < tokens.size(); i++) {
        if (tokens[i] == "model_parallel_NPU_group:") {
            model_parallel_npu_group = std::stoi(tokens[i+1]);
            // For DG0: model_parallel_npu_group = 3
        }
        // ... other parameters ...
    }
    
    // Read number of layers
    std::string secondline;
    std::getline(inFile, secondline);
    // secondline = "75"
    SIZE = std::stoi(secondline);
    // SIZE = 75
    
    layers = new Layer*[SIZE];
}
```

### Parsing Individual Layers (Workload.cc line ~1292):

**Example: Layer 1 from workload_dg0.txt**
```
layer1	-1	200	ALLGATHER	131072	200	ALLREDUCE	262144	200	ALLREDUCE	262144	1
```

**Parsed Values:**
```cpp
id = "layer1"
depen = -1
fp_compute_time = 200
fp_comm_type_s = "ALLGATHER"
fp_comm_size = 131072
ig_compute_time = 200
ig_comm_type_s = "ALLREDUCE"
ig_comm_size = 262144
wg_compute_time = 200
wg_comm_type_s = "ALLREDUCE"
wg_comm_size = 262144
wg_update_time = 1
```

**Communication Type Conversion:**

```cpp
// Forward Pass: ALLGATHER
if (fp_comm_type_s.substr(0,9) == "ALLGATHER") {
    fp_type = ComType::All_Gather;
    fp_group_type = MockNccl::GroupType::TP;  // AllGather is always TP
}

// Input Gradient: ALLREDUCE
if (ig_comm_type_s.substr(0,9) == "ALLREDUCE") {
    ig_type = ComType::All_Reduce;
    if (ig_comm_type_s == "ALLREDUCE") {
        ig_group_type = MockNccl::GroupType::TP;  // ❌ BUG! Should be DP
    }
}

// Weight Gradient: ALLREDUCE
if (wg_comm_type_s.substr(0,9) == "ALLREDUCE") {
    wg_type = ComType::All_Reduce;
    if (wg_comm_type_s == "ALLREDUCE") {
        wg_group_type = MockNccl::GroupType::DP;  // ✓ Correct
    }
}
```

**Layer Object Created:**
```cpp
Layer* l = new Layer(
    "layer1",                          // id
    i,                                  // layer_num = 0 (loop index)
    generator,                          // Sys* pointer
    this,                              // Workload* pointer
    200,                               // fp_compute_time
    ComType::All_Gather,               // fp_comm_type
    MockNccl::GroupType::TP,           // fp_group_type
    131072,                            // fp_comm_size
    fp_involved_dimensions,            // {true, false, false, ...}
    200,                               // ig_compute_time
    ComType::All_Reduce,               // ig_comm_type
    MockNccl::GroupType::TP,           // ❌ ig_group_type (WRONG!)
    262144,                            // ig_comm_size
    ig_involved_dimensions,            // {true, false, false, ...}
    200,                               // wg_compute_time
    ComType::All_Reduce,               // wg_comm_type
    MockNccl::GroupType::DP,           // ✓ wg_group_type (Correct)
    262144,                            // wg_comm_size
    wg_involved_dimensions,            // {true, true, true, ...}
    1,                                 // wg_update_time
    ParallelismPolicy::TransformerFwdInBckwd
);

layers[0] = l;
```

**This repeats for all 75 layers in workload_dg0.txt**

**Log Output (for Rank 0):**
```
Success in opening workload file
model_parallel_NPU_group is 3
```

---

## 6. NCCL GROUP INITIALIZATION

### Function: `mock_nccl_grobal_group_init()` in Sys.cc (line 1385)

```cpp
bool Sys::mock_nccl_grobal_group_init() {
    if (use_custom_groups) {
        std::cout << "Rank " << id << ": Using custom heterogeneous groups\n";
        GlobalGroup = new MockNccl::MockNcclGroup(
            global_custom_tp_groups,  // 4 TP groups
            global_custom_dp_groups,  // 3 DP groups
            gpu_type
        );
        return true;
    }
}
```

### MockNcclGroup Constructor (MockNcclGroup.cc line 163):

**Processes TP Groups:**
```cpp
int all_group_idx = 0;

// Add TP Group 0 (ranks 0,1,2)
AllGroups[0] = tp_group_0;
for (int rank : [0, 1, 2]) {
    GroupIndex[std::make_pair(rank, TP)] = 0;
}

// Generate standard rings for TP Group 0
RingChannels tp_rings_0 = genringchannels(0, TP);
// Creates ring topology: 0→1→2→0 (circular)

all_group_idx++;  // Now = 1

// Add TP Group 1 (rank 4)
AllGroups[1] = tp_group_1;
GroupIndex[std::make_pair(4, TP)] = 1;
all_group_idx++;  // Now = 2

// Add TP Group 2 (rank 3)
AllGroups[2] = tp_group_2;
GroupIndex[std::make_pair(3, TP)] = 2;
all_group_idx++;  // Now = 3

// Add TP Group 3 (ranks 5,6,7)
AllGroups[3] = tp_group_3;
for (int rank : [5, 6, 7]) {
    GroupIndex[std::make_pair(rank, TP)] = 3;
}
all_group_idx++;  // Now = 4
```

**Processes DP Groups:**
```cpp
// Add DP Group for layers [1-50]
AllGroups[4] = dp_group_0;
AllGroups[4].group_index = 4;

for (int rank : [0, 1, 2, 3]) {
    auto key = std::make_pair(rank, DP);
    
    // Add to multi-group index
    MultiGroupIndex[key].push_back(4);
    
    // Set first DP group for backward compatibility
    if (GroupIndex.find(key) == GroupIndex.end()) {
        GroupIndex[key] = 4;
    }
}

// Generate heterogeneous rings for DP Group 4 (LCM=3)
RingChannels hetero_rings_4 = gen_heterogeneous_dp_rings(0, dp_group_0);
Allheterogeneous_ringchannels[4] = hetero_rings_4;

all_group_idx++;  // Now = 5

// Add DP Group for layers [51-75]
AllGroups[5] = dp_group_1;
for (int rank : [0, 1, 2, 5, 6, 7]) {
    auto key = std::make_pair(rank, DP);
    MultiGroupIndex[key].push_back(5);
    
    // For ranks 0,1,2: GroupIndex already set to 4, don't overwrite
    // For ranks 5,6,7: This is their first DP group
    if (GroupIndex.find(key) == GroupIndex.end()) {
        GroupIndex[key] = 5;
    }
}

RingChannels hetero_rings_5 = gen_heterogeneous_dp_rings(0, dp_group_1);
Allheterogeneous_ringchannels[5] = hetero_rings_5;

all_group_idx++;  // Now = 6

// Add DP Group for layers [76-80]
AllGroups[6] = dp_group_2;
for (int rank : [4, 5, 6, 7]) {
    auto key = std::make_pair(rank, DP);
    MultiGroupIndex[key].push_back(6);
    
    if (GroupIndex.find(key) == GroupIndex.end()) {
        GroupIndex[key] = 6;
    }
}

RingChannels hetero_rings_6 = gen_heterogeneous_dp_rings(4, dp_group_2);
Allheterogeneous_ringchannels[6] = hetero_rings_6;
```

**Final State of GroupIndex and MultiGroupIndex:**

```cpp
GroupIndex = {
    {(0, TP): 0},   {(1, TP): 0},   {(2, TP): 0},
    {(3, TP): 2},
    {(4, TP): 1},
    {(5, TP): 3},   {(6, TP): 3},   {(7, TP): 3},
    
    {(0, DP): 4},   // First DP group for rank 0
    {(1, DP): 4},
    {(2, DP): 4},
    {(3, DP): 4},
    {(4, DP): 6},
    {(5, DP): 5},   // First DP group for rank 5
    {(6, DP): 5},
    {(7, DP): 5}
}

MultiGroupIndex = {
    {(0, DP): [4, 5]},   // Rank 0 in 2 DP groups!
    {(1, DP): [4, 5]},
    {(2, DP): [4, 5]},
    {(3, DP): [4]},
    {(4, DP): [6]},
    {(5, DP): [5, 6]},   // Rank 5 in 2 DP groups!
    {(6, DP): [5, 6]},
    {(7, DP): [5, 6]}
}
```

**Log Output:**
```
Rank 0: Using custom heterogeneous groups
[MockNcclGroup Constructor] Added TP Group 0 with 3 ranks
[MockNcclGroup Constructor] Generating heterogeneous rings for DP group 4 (LCM=3)
[gen_heterogeneous_dp_rings] Rank 0 generating rings for layers [1-50], LCM=3
  Chunk 0 held by ranks: [0, 3]
  Chunk 1 held by ranks: [1, 3]
  Chunk 2 held by ranks: [2, 3]
  Ring 0 topology: 0->3->0 (circular)
    Rank 0: {prev=3, next=3, recv=3, send=3}
    Rank 3: {prev=0, next=0, recv=0, send=0}
... (similar for DP Group 5 and 6)
```

---

## 7. SIMULATION EXECUTION - EVENT DRIVEN MODEL

### Workload Firing (AstraSimNetwork.cc line 574):

```cpp
for (int i = 0; i < gpu_num; i++) {
    systems[i]->workload->fire();
}
```

### Workload::fire() (Workload.cc line 1548):

```cpp
void Workload::fire() {
    call(EventType::General, NULL);
}
```

### Workload::call() (Workload.cc line 97):

```cpp
void Workload::call(EventType event, CallData* data) {
    if (counter > 0) {
        generator->try_register_event(this, EventType::Workload_Wait, NULL, counter);
        return;
    }
    
    // Route to correct iteration function based on parallelismPolicy
    if (parallelismPolicy == ParallelismPolicy::TransformerFwdInBckwd) {
        iterate_hybrid_parallel_Transformer_fwd_in_bckwd();
    }
    // ... other policies ...
}
```

---

## 8. FORWARD PASS EXECUTION

### Function: `iterate_hybrid_parallel_Transformer_fwd_in_bckwd()` (Workload.cc line 801)

**Initial State for All Ranks:**
```cpp
index = 0
current_state = LoopState::Forward_Pass
collective_issued = false
delay_loaded = false
```

### Layer 0 Forward Pass (First Iteration):

```cpp
if (current_state == LoopState::Forward_Pass) {
    // Step 1: Check if weight grad from previous layer finished
    if (!layers[0]->is_weight_grad_comm_finished_blocking()) {
        return;  // First layer, always returns true
    }
    
    // Step 2: Load compute delay
    if (delay_loaded == false) {
        counter = layers[0]->get_fwd_pass_compute();
        // counter = 200
        delay_loaded = true;
    }
    
    // Step 3: Wait for compute
    if (counter > 0) {
        generator->try_register_event(this, EventType::Workload_Wait, NULL, counter);
        return;  // ← EXIT, wait for compute to finish
    }
    
    // ... (counter becomes 0 after compute finishes, workload::call() called again)
    
    // Step 4: Issue forward pass communication
    if (!collective_issued) {
        collective_issued = true;
        layers[0]->issue_forward_pass_comm(
            SchedulingPolicy::None,
            CollectiveBarrier::Blocking);
        return;  // ← EXIT, wait for communication to finish
    }
    
    // ... (comm finishes, workload::call() called again)
    
    // Step 5: Move to next layer
    index++;  // index = 1
    delay_loaded = false;
    collective_issued = false;
    
    if (index >= SIZE) {  // 1 < 75, so false
        // Transition to Input_Gradient
    }
    
    generator->register_event(this, EventType::General, NULL, 1);
    return;  // ← EXIT, schedule next iteration
}
```

### Layer::issue_forward_pass_comm() Flow (Layer.cc line 1030):

```cpp
void Layer::issue_forward_pass_comm(SchedulingPolicy pref_scheduling, CollectiveBarrier barrier) {
    DataSet* fp = NULL;
    fwd_barrier = barrier;  // = Blocking
    collective_counter++;
    
    if (fwd_pass_comm_type == ComType::All_Gather) {
        fp = generator->generate_all_gather(
            fwd_pass_comm_size,            // 131072
            fwd_pass_comm_involved_dimensions,  // {true, false, false, ...}
            pref_scheduling,               // None
            layer_num);                    // 0
    }
    
    if (!fp->active) {
        // If traditional system disabled all dimensions
        collective_counter--;
        delete fp;
        if (barrier == CollectiveBarrier::Blocking) {
            workload->call(EventType::General, NULL);  // Continue immediately
        }
        return;
    }
    
    // Store dataset and set notifier
    fwd_pass_datasets[fp->my_id] = fp;
    fp->set_notifier(this, EventType::Fwd_Comm_Finished);
    
    // Now wait for DataSet to finish...
}
```

### Sys::generate_all_gather() → generate_collective() (Sys.cc line 1539):

**This is the CRITICAL FUNCTION where the traditional dimension-based system lives!**

```cpp
DataSet* Sys::generate_collective(
    uint64_t size,               // 131072
    int layer_num,               // 0
    LogicalTopology* topology,   // AllGather topology
    std::vector<CollectiveImplementation*> implementation_per_dimension,  // [NcclFlowModel]
    std::vector<bool> dimensions_involved,  // {true, false, false, ...}
    ComType collective_type,     // All_Gather
    SchedulingPolicy pref_scheduling,
    EventType event,
    Callable* layer_ptr) {
    
    // ❌ NO BYPASS for Forward Pass or Input_Gradient!
    // The bypass was REMOVED by the user's revert!
    
    // Traditional dimension-based system:
    uint64_t chunk_size = determine_chunk_size(size, collective_type);
    // chunk_size = 131072
    
    DataSet* dataset = new DataSet(streams);
    
    // Loop through dimensions
    for (int dim = 0; dim < topology->get_num_of_dimensions(); dim++) {
        if (!dimensions_involved[dim_mapper[dim]]) {
            continue;  // Skip disabled dimensions
        }
        
        // Generate a CollectivePhase
        CollectivePhase phase = generate_collective_phase(
            collective_type,
            layer_num,
            topology->get_basic_topology_at_dimension(dim_mapper[dim], collective_type),
            tmp,
            queue.first,
            queue.second,
            InjectionPolicy::Normal,
            implementation_per_dimension[dim_mapper[dim]],  // NcclFlowModel
            boost_mode);
        
        vect.push_back(phase);
    }
    
    // Create and inject stream
    StreamBaseline* newStream = new StreamBaseline(this, dataset, stream_counter++, vect, pri);
    insert_into_ready_list(newStream);
    
    streams_injected += count;
    dataset->total_streams = count;
    
    return dataset;
}
```

### generate_collective_phase() for NcclFlowModel (Sys.cc line 1198):

```cpp
if (collective_implementation->type == CollectiveImplementationType::NcclFlowModel) {
    ParallelStrategy comm_ps;
    
    // Determine communication strategy based on current workload state
    if (workload->current_state == Workload::LoopState::Forward_Pass) {
        comm_ps = static_cast<ParallelStrategy>(workload->layers[workload->index]->fwd_pass_group_type);
        // comm_ps = TP (for AllGather)
    }
    
    // Get NCCL info and flow models
    nccl_info = get_nccl_Info(comm_ps, data_size, collective_type);
    ptr_FlowModels = generate_flow_model(comm_ps, data_size, collective_type);
    
    // Create NcclTreeFlowModel with the flow models
    CollectivePhase vn(
        this,
        queue_id,
        new NcclTreeFlowModel(
            collective_type,
            id,
            layer_num,
            (RingTopology*)topology,
            data_size,
            direction,
            injection_policy,
            boost_mode,
            RingFlowModels,
            channels.size()));
    return vn;
}
```

### generate_flow_model() (Sys.cc line 1511):

```cpp
std::shared_ptr<void> Sys::generate_flow_model(ParallelStrategy comm_ps, uint64_t data_size, ComType collective_type) {
    MockNccl::MockNcclComm* pComm = mock_nccl_comms[comm_ps];
    // For TP forward pass: pComm = mock_nccl_comms[TP]
    
    MockNccl::State current_state;
    switch (this->workload->current_state) {
        case Workload::LoopState::Forward_Pass:
            current_state = MockNccl::State::Forward_Pass;
            break;
    }
    
    // Calculate actual layer number
    int actual_layer_num = this->workload->index;  // = 0
    if (device_group_layer_start != -1) {
        actual_layer_num = device_group_layer_start + this->workload->index;
        // For Rank 0: actual_layer_num = 1 + 0 = 1
        // For Rank 4: actual_layer_num = 76 + 0 = 76
        // For Rank 5: actual_layer_num = 51 + 0 = 51
    }
    
    return pComm->get_flow_model(data_size, collective_type, actual_layer_num, current_state);
}
```

**Log Output:**
```
[generate_flow_model] Rank 0 workload_index=0 device_group_layer_start=1 → actual_layer_num=1
```

### MockNcclComm::get_flow_model() → MockNcclGroup::getFlowModels() (MockNcclGroup.cc line 584):

```cpp
std::shared_ptr<void> MockNcclGroup::getFlowModels(...) {
    if (type == DP) {
        // Layer-aware lookup for DP
        gp_idx = getDPGroupForLayer(rank, layer_num);
    } else {
        // Single-group lookup for TP
        gp_idx = GroupIndex[std::make_pair(rank, type)];
    }
    
    // For TP forward pass of rank 0 layer 1:
    // gp_idx = GroupIndex[{0, TP}] = 0
    
    // Generate flow models
    return genFlowModels(type, rank, op, data_size, gp_idx);
}
```

**This continues for all 75 layers during forward pass...**

### Layer 74 Forward Pass Completion:

```cpp
index++;  // index = 75
if (index >= SIZE) {  // 75 >= 75, TRUE!
    current_state = LoopState::Input_Gradient;
    index--;  // index = 74
}
generator->register_event(this, EventType::General, NULL, 1);
```

**Log Output:**
```
chunk size is: 131072 , size is: 131072 , layer_num is: 0 , node: 0
chunk size is: 131072 , size is: 131072 , layer_num is: 1 , node: 0
...
chunk size is: 131072 , size is: 131072 , layer_num is: 74 , node: 0
```

---

## 9. BACKWARD PASS EXECUTION

### Transition to Input_Gradient State:

```cpp
current_state = LoopState::Input_Gradient
index = 74
```

### Layer 74 Input Gradient Execution:

```cpp
} else if (current_state == LoopState::Input_Gradient) {
    // Step 1: Check for checkpoint handling
    if (layers[74]->needs_fwd_in_bckwd_initiation && !checkpoint_initiated) {
        // For our workload: needs_fwd_in_bckwd_initiation = false (checkpoints: 0)
        // So this is SKIPPED
    }
    
    // Step 2: Load compute delay
    if (delay_loaded == false) {
        counter = layers[74]->get_input_grad_compute();
        // counter = 200
        delay_loaded = true;
    }
    
    // Step 3: Wait for compute
    if (counter > 0) {
        generator->try_register_event(this, EventType::Workload_Wait, NULL, counter);
        return;  // ← EXIT
    }
    
    // ... (counter becomes 0 after compute finishes)
    
    // Step 4: Issue input gradient communication
    if (!collective_issued) {
        collective_issued = true;
        layers[74]->issue_input_grad_comm(
            SchedulingPolicy::LIFO,
            CollectiveBarrier::Blocking);
        return;  // ← EXIT
    }
    
    // ... (comm finishes)
    
    // Step 5: Transition to Weight_Gradient
    checkpoint_initiated = false;
    collective_issued = false;
    delay_loaded = false;
    current_state = LoopState::Weight_Gradient;
    generator->register_event(this, EventType::General, NULL, 1);
    return;
}
```

### Layer::issue_input_grad_comm() (Layer.cc line 1210):

```cpp
void Layer::issue_input_grad_comm(...) {
    DataSet* ig = NULL;
    ig_barrier = barrier;  // = Blocking
    collective_counter++;
    
    if (input_grad_comm_type == ComType::All_Reduce) {
        ig = generator->generate_all_reduce(
            input_grad_comm_size,                      // 262144
            input_grad_comm_involved_dimensions,       // {true, false, false, ...}
            pref_scheduling,                           // LIFO
            layer_num);                                // 74
    }
    
    // ❌ CRITICAL: ig_group_type = TP (should be DP!)
    // So generate_all_reduce will use TP communication, not DP!
}
```

### Sys::generate_all_reduce() → generate_collective() (Sys.cc line 1539):

**WITHOUT the bypass (user reverted it), the traditional system runs:**

```cpp
DataSet* Sys::generate_collective(...) {
    // NO BYPASS - traditional system only
    
    // For TP All_Reduce with involved_dimensions = {true, false, false, ...}
    // Only dimension 0 is involved
    
    for (int dim = 0; dim < topology->get_num_of_dimensions(); dim++) {
        if (!dimensions_involved[dim_mapper[dim]]) {
            continue;  // Skip dimension 1, 2, 3, ...
        }
        
        // Generate phase for dimension 0 (TP dimension)
        phase = generate_collective_phase(...);
        vect.push_back(phase);
    }
    
    // For ranks 0,1,2 (TP=3):
    // Creates TP AllReduce within ranks 0,1,2
    // Does NOT create DP communication with rank 3 or ranks 5,6,7!
}
```

**Log Output:**
```
chunk size is: 262144 , size is: 262144 , layer_num is: 74 , node: 0
info: all-reduce input grad collective issued for layer: layer75, involved dimensions:  1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
```

**The "involved dimensions: 1, 0, 0, 0, 0, 0, 0, 0, 0, 0" indicates:**
- Dimension 0 = TRUE (TP dimension)
- Dimensions 1-9 = FALSE (DP and other dimensions)

---

## 10. WEIGHT GRADIENT EXECUTION

### Transition to Weight_Gradient State:

```cpp
current_state = LoopState::Weight_Gradient
index = 74
```

### Layer 74 Weight Gradient Execution:

```cpp
} else if (current_state == LoopState::Weight_Gradient) {
    // Step 1: Load compute delay
    if (delay_loaded == false) {
        counter = layers[74]->get_weight_grad_compute();
        // counter = 200
        delay_loaded = true;
    }
    
    // Step 2: Wait for compute
    if (counter > 0) {
        generator->try_register_event(this, EventType::Workload_Wait, NULL, counter);
        return;  // ← EXIT
    }
    
    // ... (counter becomes 0)
    
    // Step 3: Issue weight gradient communication
    if (!collective_issued) {
        collective_issued = true;
        layers[74]->issue_weight_grad_comm(
            SchedulingPolicy::FIFO,
            CollectiveBarrier::Non_Blocking);
    }
    
    // Step 4: Wait for Input_Gradient to finish (❌ BUG!)
    if (!layers[74]->is_input_grad_comm_finished_blocking()) {
        return;  // ← Waits for IG to finish before WG can proceed
    }
    
    // Step 5: Transition logic
    collective_issued = false;
    delay_loaded = false;
    if (index >= 0) {
        index--;  // index = 73
    }
    if (index == -1) {
        // Restart forward pass
        index = 0;
        current_state = LoopState::Forward_Pass;
    } else {
        // Continue backward pass
        current_state = LoopState::Input_Gradient;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
}
```

### Layer::issue_weight_grad_comm() (Layer.cc line 1392):

```cpp
void Layer::issue_weight_grad_comm(...) {
    DataSet* wg = NULL;
    wg_barrier = barrier;  // = Non_Blocking
    collective_counter++;
    
    if (weight_grad_comm_type == ComType::All_Reduce) {
        wg = generator->generate_all_reduce(
            weight_grad_comm_size,                     // 262144
            weight_grad_comm_involved_dimensions,      // depends on workload
            pref_scheduling,                           // FIFO
            layer_num);                                // 74
    }
    
    // ✓ weight_grad_group_type = DP (correct!)
}
```

### Sys::generate_all_reduce() for Weight Gradient:

**WITHOUT the bypass, uses traditional dimension-based system:**

For ranks 0,1,2 (TP=3), the `decode_involved_dimensions()` function sets:
```cpp
weight_grad_comm_involved_dimensions = {false, true, true, ...}
// Dimension 0 (TP) = FALSE  ← ❌ This disables TP dimension for WG!
// Dimensions 1+ (DP) = TRUE
```

**This causes:**
```cpp
for (int dim = 0; dim < topology->get_num_of_dimensions(); dim++) {
    if (!dimensions_involved[dim_mapper[dim]]) {
        continue;  // Skips TP dimension
    }
    // ... creates phases for DP dimensions ...
}

// But vect is empty because DP dimensions are also disabled!
// So dataset->active = false
```

**Result:** Weight Gradient DataSet is marked as INACTIVE for ranks 0,1,2!

**Log Output:**
```
info: all-reduce weight grad collective issued for layer: layer75 with size: 262144, involved dimensions:  1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
```

---

## 11. WHAT SHOULD HAPPEN (CORRECT BEHAVIOR)

### Expected Backward Pass Flow for Ranks 0,1,2:

```
Layer 74:
  IG State → Issue IG comm (DP AllReduce with ranks 0,1,2,5,6,7) → Wait → Finish
  ↓
  WG State → Issue WG comm (DP AllReduce with ranks 0,1,2,5,6,7) → Wait → Finish
  ↓ index-- (index=73)
  ↓ Transition to IG State
  
Layer 73:
  IG State → Issue IG comm (DP AllReduce with ranks 0,1,2,5,6,7) → Wait → Finish
  ↓
  WG State → Issue WG comm (DP AllReduce with ranks 0,1,2,5,6,7) → Wait → Finish
  ↓ index-- (index=72)
  ↓ Transition to IG State

... (continues until index=0)

Layer 0:
  IG State → Issue IG comm → Finish
  ↓
  WG State → Issue WG comm → Finish
  ↓ index-- (index=-1)
  ↓ Restart: index=0, state=Forward_Pass
```

### Expected DP Communications:

**For layers 1-50** (overlap between DG0 and DG2):
```
DP Group 4: ranks [0,1,2,3], LCM=3

Chunk 0: held by ranks [0, 3]
  Ring: 0 → 3 → 0
  Communications:
    - Rank 0 sends to rank 3
    - Rank 3 sends to rank 0

Chunk 1: held by ranks [1, 3]
  Ring: 1 → 3 → 1
  Communications:
    - Rank 1 sends to rank 3
    - Rank 3 sends to rank 1

Chunk 2: held by ranks [2, 3]
  Ring: 2 → 3 → 2
  Communications:
    - Rank 2 sends to rank 3
    - Rank 3 sends to rank 2
```

**For layers 51-75** (overlap between DG0 and DG3):
```
DP Group 5: ranks [0,1,2,5,6,7], LCM=3

Chunk 0: held by ranks [0, 5]
  Communications: 0 ↔ 5

Chunk 1: held by ranks [1, 6]
  Communications: 1 ↔ 6

Chunk 2: held by ranks [2, 7]
  Communications: 2 ↔ 7
```

**Expected sim_send messages for EACH layer in layers 1-50:**
```
[Sys::sim_send] Rank 0 sending to rank 3 ... layer=X
[Sys::sim_send] Rank 3 sending to rank 0 ... layer=X
[Sys::sim_send] Rank 1 sending to rank 3 ... layer=X
[Sys::sim_send] Rank 3 sending to rank 1 ... layer=X
[Sys::sim_send] Rank 2 sending to rank 3 ... layer=X
[Sys::sim_send] Rank 3 sending to rank 2 ... layer=X
```

**Expected sim_send messages for EACH layer in layers 51-75:**
```
[Sys::sim_send] Rank 0 sending to rank 5 ... layer=X
[Sys::sim_send] Rank 5 sending to rank 0 ... layer=X
[Sys::sim_send] Rank 1 sending to rank 6 ... layer=X
[Sys::sim_send] Rank 6 sending to rank 1 ... layer=X
[Sys::sim_send] Rank 2 sending to rank 7 ... layer=X
[Sys::sim_send] Rank 7 sending to rank 2 ... layer=X
```

**Total expected DP communications:**
- Layers 1-50: 50 layers × 6 messages/layer = 300 messages (bidirectional)
- Layers 51-75: 25 layers × 6 messages/layer = 150 messages (bidirectional)
- Layers 76-80: 5 layers × 6 messages/layer = 30 messages (bidirectional)
- **Total: 480 bidirectional DP communications**

---

## 12. WHAT IS HAPPENING (ACTUAL BEHAVIOR)

### Current Simulation Flow:

**Forward Pass: Layers 0-74** ✓ Works correctly

**Input_Gradient: Layer 74 ONLY**
```cpp
// Ranks 0,1,2 execute:
issue_input_grad_comm(layer=74)
  → generate_all_reduce()
    → generate_collective()
      → ig_group_type = TP (❌ WRONG!)
      → involved_dimensions = {true, false, ...}
      → Creates TP AllReduce within [0,1,2]
      → Does NOT communicate with ranks 5,6,7!
```

**Weight_Gradient: Layer 74 ONLY**
```cpp
// Ranks 0,1,2 execute:
issue_weight_grad_comm(layer=74)
  → generate_all_reduce()
    → generate_collective()
      → wg_group_type = DP (✓ Correct!)
      → involved_dimensions = {false, true, true, ...}
      → Dimension 0 (TP) disabled
      → Other dimensions enabled BUT...
      → Traditional system marks DataSet as INACTIVE
      → Communication SKIPPED!
```

**Result:** Only TP communication happens for Input_Gradient layer 74. Weight_Gradient is skipped. Backward pass stops.

**Actual sim_send messages:**
```
Only 12 total messages found!
- Rank 3 → 0,1,2: layer 49 (only)
- Ranks 0,1,2 → 5,6,7: layer 74 (only)
- Ranks 5,6,7 ↔ 4: layer 29, layer 80 (only final layers)
```

---

## 13. ROOT CAUSE ANALYSIS

### BUG #1: Input_Gradient Group Type Incorrect

**File:** `Workload.cc` line 1390
```cpp
if (ig_comm_type_s == "ALLREDUCE") {
    ig_group_type = MockNccl::GroupType::TP;  // ❌ WRONG!
}
```

**Should be:**
```cpp
if (ig_comm_type_s == "ALLREDUCE") {
    ig_group_type = MockNccl::GroupType::DP;  // ✓ Correct
}
```

**Impact:** Input_Gradient uses TP communication instead of DP, so ranks don't communicate across device groups.

### BUG #2: Weight_Gradient Waiting for Input_Gradient

**File:** `Workload.cc` line 853
```cpp
if (!layers[index]->is_input_grad_comm_finished_blocking()) {
    return;  // ❌ WRONG! Should check weight_grad_comm_finished
}
```

**Should be:**
```cpp
if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
    return;  // ✓ Correct
}
```

**Impact:** Weight_Gradient waits for Input_Gradient instead of its own communication, causing synchronization issues.

### BUG #3: No MockNccl Bypass for DP Communications

**Issue:** The traditional dimension-based system (`Sys::generate_collective()`) is designed for HOMOGENEOUS setups where:
- All ranks have the same TP size
- DP is uniform across all ranks
- `involved_dimensions` correctly maps to TP/DP

For HETEROGENEOUS setups:
- Different TP sizes create different chunk granularities
- Ranks with TP>1 get `involved_dimensions[0]=false` for Weight_Gradient
- This disables the TP dimension, but DP dimensions also fail
- Result: DataSet marked as INACTIVE, communication skipped

**Solution Required:** Implement MockNccl bypass that:
1. Detects DP Input_Gradient and Weight_Gradient
2. Uses layer-aware DP group lookup
3. Generates heterogeneous flow models
4. Bypasses traditional dimension-based system entirely

---

## 14. THE COMPLETE FIX REQUIRED

### Fix #1: Update Input_Gradient Group Type

**File:** `Workload.cc` line 1390
```cpp
if (ig_comm_type_s == "ALLREDUCE") {
    ig_group_type = MockNccl::GroupType::DP;  // Changed from TP to DP
}
```

### Fix #2: Fix Weight_Gradient Synchronization

**File:** `Workload.cc` line 853
```cpp
if (!layers[index]->is_weight_grad_comm_finished_blocking()) {  // Changed from is_input_grad
    return;
}
```

### Fix #3: Implement MockNccl Bypass in Sys::generate_collective()

**File:** `Sys.cc` at the beginning of `generate_collective()` (after line 1548)
```cpp
// Add BEFORE the traditional system:

// Special handling for heterogeneous DP using MockNccl
// Apply bypass for Input_Gradient and Weight_Gradient All_Reduce when using NcclFlowModel
// ONLY for DP communications (not TP)

bool is_input_gradient_bypass = (workload != nullptr && 
    workload->current_state == Workload::LoopState::Input_Gradient &&
    workload->index >= 0 && workload->index < workload->SIZE &&
    workload->layers[workload->index] != nullptr &&
    workload->layers[workload->index]->input_grad_comm_type == ComType::All_Reduce &&
    workload->layers[workload->index]->input_grad_group_type == MockNccl::GroupType::DP &&
    implementation_per_dimension.size() > 0 &&
    implementation_per_dimension[0]->type == CollectiveImplementationType::NcclFlowModel);

bool is_weight_gradient_bypass = (workload != nullptr && 
    workload->current_state == Workload::LoopState::Weight_Gradient &&
    workload->index >= 0 && workload->index < workload->SIZE &&
    workload->layers[workload->index] != nullptr &&
    workload->layers[workload->index]->weight_grad_comm_type == ComType::All_Reduce &&
    workload->layers[workload->index]->weight_grad_group_type == MockNccl::GroupType::DP &&
    implementation_per_dimension.size() > 0 &&
    implementation_per_dimension[0]->type == CollectiveImplementationType::NcclFlowModel);

if (is_input_gradient_bypass || is_weight_gradient_bypass) {
    std::string bypass_type = is_weight_gradient_bypass ? "Weight_Gradient" : "Input_Gradient";
    std::cout << "[Sys::generate_collective] Rank " << id 
              << " using MockNccl bypass for DP " << bypass_type << " layer " << layer_num 
              << " size=" << size << std::endl;
    
    // Create a single-stream dataset
    DataSet* dataset = new DataSet(1);
    #ifdef PHY_MTP
    if (event != EventType::NONE && layer_ptr != nullptr) {
        dataset->set_notifier(layer_ptr, event);
    }
    #endif
    
    int pri = get_priority(pref_scheduling);
    std::list<CollectivePhase> vect;
    
    // Create a single collective phase using MockNccl
    std::pair<int, RingTopology::Direction> queue = vLevels->get_next_queue_at_level(0);
    BasicLogicalTopology* dummy_topology = topology->get_basic_topology_at_dimension(0, collective_type);
    
    CollectivePhase phase = generate_collective_phase(
        collective_type,
        layer_num,
        dummy_topology,
        size,
        queue.first,
        queue.second,
        InjectionPolicy::Normal,
        implementation_per_dimension[0],
        boost_mode);
    
    vect.push_back(phase);
    
    // Create and inject the stream
    StreamBaseline* newStream = new StreamBaseline(this, dataset, stream_counter++, vect, pri);
    newStream->current_queue_id = -1;
    #ifdef PHY_MTP
    insert_into_running_list(newStream);
    #endif
    insert_into_ready_list(newStream);
    
    streams_injected += 1;
    dataset->total_streams = 1;
    dataset->active = true;
    
    return dataset;  // ← BYPASS traditional system
}

// Traditional system continues only if bypass didn't trigger
```

---

## 15. VERIFICATION OF CORRECT BEHAVIOR

### After Applying All 3 Fixes:

**Expected Log Output for Layer 1 (first backward layer):**

**For Ranks 0,1,2 (Input_Gradient):**
```
[Sys::generate_collective] Rank 0 using MockNccl bypass for DP Input_Gradient layer 0 size=262144
[generate_flow_model] Rank 0 workload_index=0 device_group_layer_start=1 → actual_layer_num=1
[getFlowModels] Rank 0 layer 1 -> DP group 4
[genAllReduceRingFlowModels] ENTRY: Rank 0 type=DP received gp_idx=4
[genAllReduceRingFlowModels] Rank 0 using HETEROGENEOUS rings for DP group 4 (3 chunk-specific rings)
  Ring 0 topology: 0->3->0
  [Flow Generation] Ring 0 Chunk 0: Flow X from rank 0 to rank 3
  [Flow Generation] Ring 0 Chunk 0: Flow X+1 from rank 3 to rank 0
[Sys::sim_send] Rank 0 sending to rank 3 tag=... count=... layer=0
[Sys::sim_send] Rank 3 sending to rank 0 tag=... count=... layer=0
```

**For Ranks 0,1,2 (Weight_Gradient):**
```
[Sys::generate_collective] Rank 0 using MockNccl bypass for DP Weight_Gradient layer 0 size=262144
[generate_flow_model] Rank 0 workload_index=0 device_group_layer_start=1 → actual_layer_num=1
[getFlowModels] Rank 0 layer 1 -> DP group 4
[Sys::sim_send] Rank 0 sending to rank 3 tag=... count=... layer=0
[Sys::sim_send] Rank 3 sending to rank 0 tag=... count=... layer=0
```

**This should repeat for ALL 75 layers during the backward pass!**

---

## 16. WHY THE CURRENT CODE FAILS

### The Reverted State:

1. **Input_Gradient group type** = TP (should be DP)
   - Causes IG to use TP communication
   - No cross-device-group communication

2. **MockNccl bypass** = REMOVED by user
   - Weight_Gradient falls back to traditional system
   - Traditional system disables TP dimension for TP>1 ranks
   - DataSets marked as INACTIVE
   - No communication happens

3. **Weight_Gradient synchronization bug** = Still present
   - WG waits for IG to finish
   - But IG never finishes for intermediate layers
   - Backward pass stops after first layer

### The Execution Pattern We're Seeing:

```
Forward Pass: Layers 0-74 ✓
  ↓
Input_Gradient: Layer 74
  - Uses TP communication (❌ wrong, should be DP)
  - Only communicates within TP group [0,1,2]
  - Finishes quickly
  ↓
Weight_Gradient: Layer 74
  - Tries to use DP communication
  - Traditional system marks as INACTIVE
  - Communication SKIPPED
  ↓
Transition to Input_Gradient layer 73
  BUT... Weight_Gradient never finished!
  So simulation hangs or terminates
```

**This explains why we only see 12 sim_send messages and no bidirectional DP communications!**

---

## SUMMARY OF REQUIRED FIXES

To make the heterogeneous DP system work correctly:

1. ✅ Change `ig_group_type` from TP to DP for ALLREDUCE (Workload.cc line 1390)
2. ✅ Fix Weight_Gradient to wait for its own comm, not Input_Gradient (Workload.cc line 853)
3. ✅ Re-implement the MockNccl bypass in `Sys::generate_collective()` to handle both IG and WG DP communications

Without ALL THREE fixes, the bidirectional DP communications will not work correctly.




