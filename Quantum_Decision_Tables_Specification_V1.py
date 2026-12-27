# Quantum_Decision_Tables_Specification 



# =============================================================================
# Quantum_Decision_Tables_Specification_V1.py
# =============================================================================
#
# Quantum Decision Tables Specification V1
#
# Quantum Boolean Logic
# Decision Table with 64 Historical States
# Eight Complementary Specifications
# Adaptive Evidence Reliability
# Quantum Rule Interference
# Common Specification Intersection
# Exact Joint Normalization
# Exact Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple Silicon M1 Pro | 16 GB RAM
#
# =============================================================================


import math
import random
import re

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


# =============================================================================
# CSV
# =============================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# =============================================================================
# CONFIGURATION
# =============================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

N_PREDICATES = 6
N_STATES = 2 ** N_PREDICATES

N_RULES = 8
ACTIVE_RULES = 4

LOGIC_QUBITS = 10
INTERFERENCE_QUBITS = 4

INTERFERENCE_DIM = 2 ** INTERFERENCE_QUBITS

ALL_RULES_MASK = (
    (1 << N_RULES) - 1
)

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_HISTORY = 150

BATCH_SIZE = 128

DETAILS = False

EPS = 1.0e-14

NUMBER_INDICES = np.arange(
    N_NUMBERS,
    dtype=np.int64,
)

RULE_INDICES = np.arange(
    N_RULES,
    dtype=np.int64,
)

RULE_BITS = (
    1 << RULE_INDICES
)

EXPECTED_COMBINATIONS = math.comb(
    N_NUMBERS,
    DRAW_SIZE,
)


# =============================================================================
# PARAMETERS
# =============================================================================

MEMORY_STRENGTHS = (
    4.0,
    16.0,
    64.0,
)

INTERFERENCE_ANGLES = (
    -math.pi / 4.0,
    0.0,
    math.pi / 4.0,
)

QUANTUM_POWERS = (
    -1.00,
    -0.50,
    -0.20,
    -0.05,
    0.05,
    0.20,
    0.50,
    1.00,
)

SPECIFICATION_COUPLINGS = (
    -0.75,
    -0.25,
    0.25,
    0.75,
)

RARE_SUPPORT = 8


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class Parameters:

    memory_strength: float
    interference_angle: float
    quantum_power: float
    specification_coupling: float


@dataclass
class LogicTable:

    circuit: QuantumCircuit
    activation: np.ndarray
    masks: np.ndarray
    selector_amplitudes: np.ndarray


@dataclass
class EvidenceMemory:

    state_count: np.ndarray
    state_hits: np.ndarray
    rule_count: np.ndarray
    rule_hits: np.ndarray
    pooled_rule_count: np.ndarray
    pooled_rule_hits: np.ndarray
    common_observed: np.ndarray
    common_expected: np.ndarray
    common_effect: np.ndarray
    transitions: int


@dataclass
class QuantumTable:

    amplitudes: np.ndarray
    scores: np.ndarray
    categories: np.ndarray
    circuit: QuantumCircuit
    operator: np.ndarray


@dataclass
class Result:

    filename: str
    validation_nll: float
    test_nll: float
    next_numbers: tuple
    parameters: Parameters
    next_scores: np.ndarray
    next_weights: np.ndarray
    next_masks: np.ndarray
    next_categories: np.ndarray
    common_effect: np.ndarray
    next_log_probability: float
    unconstrained_next: tuple
    history: np.ndarray


# =============================================================================
# NUMERICAL SAFETY
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check_finite(array, name):

    require(
        np.all(np.isfinite(array)),
        f"{name}: neispravne numericke vrednosti.",
    )


def check_unitary(matrix, name):

    identity = np.eye(
        matrix.shape[0],
        dtype=np.complex128,
    )

    error = float(
        np.max(
            np.abs(
                matrix.conj().T @ matrix
                - identity
            )
        )
    )

    require(
        np.isfinite(error)
        and error < 1.0e-9,
        f"{name}: greska unitarnosti {error}",
    )


# =============================================================================
# CSV READER
# =============================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = [
                field
                for field in re.split(
                    r"[,;\s]+",
                    line,
                )
                if field
            ]

            if len(fields) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"pronadjeno {len(fields)} brojeva."
                )

            try:

                numbers = tuple(
                    int(field)
                    for field in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan numericki zapis."
                ) from error

            if len(set(numbers)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "brojevi moraju biti od 1 do 39."
                )

            rows.append(
                tuple(sorted(numbers))
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= MIN_HISTORY,
        f"{path.name}: nedovoljna istorija.",
    )

    require(
        draws.shape == (len(draws), DRAW_SIZE),
        f"{path.name}: pogresan oblik podataka.",
    )

    return draws


def encode_draws(draws):

    occupation = np.zeros(
        (
            len(draws),
            N_NUMBERS,
        ),
        dtype=np.int64,
    )

    occupation[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1

    require(
        np.all(
            occupation.sum(axis=1) == DRAW_SIZE
        ),
        "Neispravno kodiranje kombinacija.",
    )

    return occupation


# =============================================================================
# SIX CAUSAL PREDICATES
# =============================================================================
#
# Za stanje neposredno nakon poznatog kola t:
#
# A = broj je prisutan u poslednjem kolu.
#
# B = broj je prisutan u najmanje jednom od prethodna
#     tri kola, bez poslednjeg kola.
#
# C = broj je prisutan najmanje dva puta u poslednjih
#     osam kola.
#
# D = dugo čekanje u odnosu na istorijski prosečni
#     završeni interval tog broja.
#
# E = poslednji završeni interval je kraći nego prethodni.
#
# F = broj je u neposrednoj istoriji imao jaču aktivnost
#     nego tokom prethodnog vremenskog bloka.
#
# Svi predikati koriste isključivo poznatu istoriju.
#
# =============================================================================

def build_decision_states(occupation):

    n = len(occupation)

    cumulative = np.zeros(
        (
            n + 1,
            N_NUMBERS,
        ),
        dtype=np.int64,
    )

    cumulative[1:] = np.cumsum(
        occupation,
        axis=0,
    )

    states = np.zeros(
        (
            n,
            N_NUMBERS,
        ),
        dtype=np.int64,
    )

    last_seen = np.full(
        N_NUMBERS,
        -1,
        dtype=np.int64,
    )

    last_interval = np.zeros(
        N_NUMBERS,
        dtype=np.int64,
    )

    previous_interval = np.zeros_like(
        last_interval
    )

    interval_sum = np.zeros(
        N_NUMBERS,
        dtype=np.float64,
    )

    interval_count = np.zeros(
        N_NUMBERS,
        dtype=np.int64,
    )

    for t in range(n):

        selected = np.flatnonzero(
            occupation[t]
        )

        for number in selected:

            previous = int(
                last_seen[number]
            )

            if previous >= 0:

                gap = t - previous

                previous_interval[number] = (
                    last_interval[number]
                )

                last_interval[number] = gap

                interval_sum[number] += gap

                interval_count[number] += 1

            last_seen[number] = t

        age = np.where(
            last_seen >= 0,
            t - last_seen,
            t + 1,
        )

        average_interval = np.divide(
            interval_sum,
            interval_count,
            out=np.zeros_like(interval_sum),
            where=interval_count > 0,
        )

        previous_three = (
            cumulative[t]
            - cumulative[max(0, t - 3)]
        )

        last_eight = (
            cumulative[t + 1]
            - cumulative[max(0, t + 1 - 8)]
        )

        recent_left = max(
            0,
            t + 1 - 6,
        )

        older_left = max(
            0,
            t + 1 - 12,
        )

        recent_count = (
            cumulative[t + 1]
            - cumulative[recent_left]
        )

        older_count = (
            cumulative[recent_left]
            - cumulative[older_left]
        )

        recent_length = (
            t + 1 - recent_left
        )

        older_length = (
            recent_left - older_left
        )

        a = (
            occupation[t] == 1
        )

        b = (
            previous_three > 0
        )

        c = (
            last_eight >= 2
        )

        d = (
            (interval_count > 0)
            & (age > average_interval)
        )

        e = (
            (previous_interval > 0)
            & (
                last_interval
                < previous_interval
            )
        )

        if older_length > 0:

            f = (
                recent_count * older_length
                > older_count * recent_length
            )

        else:

            f = np.zeros(
                N_NUMBERS,
                dtype=bool,
            )

        states[t] = (
            a.astype(np.int64)
            | (b.astype(np.int64) << 1)
            | (c.astype(np.int64) << 2)
            | (d.astype(np.int64) << 3)
            | (e.astype(np.int64) << 4)
            | (f.astype(np.int64) << 5)
        )

    require(
        np.all(
            (states >= 0)
            & (states < N_STATES)
        ),
        "Neispravno stanje tabele odluka.",
    )

    return states


# =============================================================================
# SPECIFICATION PATTERN
# =============================================================================
#
# R0 = A AND B
# R1 = NOT(A AND B)
#
# R2 = C OR D
# R3 = NOT(C OR D)
#
# R4 = E AND NOT F
# R5 = NOT(E AND NOT F)
#
# R6 = A OR NOT C
# R7 = NOT(A OR NOT C)
#
# Svaki komplementarni par daje jedno aktivno pravilo.
#
# Za svaki od 64 moguća ulaza aktivna su četiri pravila.
#
# =============================================================================

def reference_specifications(state):

    a = bool(state & 1)
    b = bool(state & 2)
    c = bool(state & 4)
    d = bool(state & 8)
    e = bool(state & 16)
    f = bool(state & 32)

    values = (
        a and b,
        not (a and b),
        c or d,
        not (c or d),
        e and not f,
        not (e and not f),
        a or not c,
        not (a or not c),
    )

    return np.asarray(
        values,
        dtype=np.int64,
    )


# =============================================================================
# QISKIT BOOLEAN SPECIFICATION ORACLE
# =============================================================================
#
# q0 ... q5 = šest istorijskih predikata
# q6 ... q8 = indeks pravila
# q9        = rezultat specifikacije
#
# Reversible operation:
#
# |x>|r>|y> -> |x>|r>|y XOR specification_r(x)>
#
# =============================================================================

def controlled_literal_gate(
    circuit,
    rule,
    literals,
):

    selector = [
        6,
        7,
        8,
    ]

    negative_controls = []

    # Indeks pravila.

    for bit, qubit in enumerate(selector):

        if ((rule >> bit) & 1) == 0:

            negative_controls.append(
                qubit
            )

    controls = selector.copy()

    # AND nad pozitivnim i negativnim literalima.

    for qubit, required_value in literals:

        controls.append(
            qubit
        )

        if required_value == 0:

            negative_controls.append(
                qubit
            )

    for qubit in negative_controls:

        circuit.x(
            qubit
        )

    circuit.mcx(
        controls,
        9,
    )

    for qubit in reversed(
        negative_controls
    ):

        circuit.x(
            qubit
        )


def add_specification(
    circuit,
    rule,
    literals,
    complement=False,
):

    if complement:

        controlled_literal_gate(
            circuit,
            rule,
            (),
        )

    controlled_literal_gate(
        circuit,
        rule,
        literals,
    )


def build_logic_circuit():

    circuit = QuantumCircuit(
        LOGIC_QUBITS
    )

    # Superpozicija svih osam specifikacija.

    circuit.h(6)
    circuit.h(7)
    circuit.h(8)

    # R0 = A AND B

    add_specification(
        circuit,
        0,
        (
            (0, 1),
            (1, 1),
        ),
    )

    # R1 = NOT(A AND B)

    add_specification(
        circuit,
        1,
        (
            (0, 1),
            (1, 1),
        ),
        complement=True,
    )

    # R2 = C OR D
    # De Morgan: NOT((NOT C) AND (NOT D))

    add_specification(
        circuit,
        2,
        (
            (2, 0),
            (3, 0),
        ),
        complement=True,
    )

    # R3 = NOT C AND NOT D

    add_specification(
        circuit,
        3,
        (
            (2, 0),
            (3, 0),
        ),
    )

    # R4 = E AND NOT F

    add_specification(
        circuit,
        4,
        (
            (4, 1),
            (5, 0),
        ),
    )

    # R5 = NOT(E AND NOT F)

    add_specification(
        circuit,
        5,
        (
            (4, 1),
            (5, 0),
        ),
        complement=True,
    )

    # R6 = A OR NOT C
    # De Morgan: NOT((NOT A) AND C)

    add_specification(
        circuit,
        6,
        (
            (0, 0),
            (2, 1),
        ),
        complement=True,
    )

    # R7 = NOT A AND C

    add_specification(
        circuit,
        7,
        (
            (0, 0),
            (2, 1),
        ),
    )

    return circuit


# =============================================================================
# QISKIT DECISION TABLE
# =============================================================================

def build_quantum_logic_table():

    circuit = build_logic_circuit()

    activation = np.zeros(
        (
            N_STATES,
            N_RULES,
        ),
        dtype=np.int64,
    )

    masks = np.zeros(
        N_STATES,
        dtype=np.int64,
    )

    selector_amplitudes = np.zeros(
        (
            N_STATES,
            N_RULES,
        ),
        dtype=np.complex128,
    )

    for state in range(N_STATES):

        initial = Statevector.from_int(
            state,
            2 ** LOGIC_QUBITS,
        )

        evolved = initial.evolve(
            circuit
        )

        amplitudes = np.asarray(
            evolved.data,
            dtype=np.complex128,
        ).reshape(
            2,
            N_RULES,
            N_STATES,
        )

        selected = amplitudes[
            1,
            :,
            state,
        ].copy()

        probabilities = np.abs(
            selected
        ) ** 2

        active = (
            probabilities > 0.5 / N_RULES
        )

        require(
            int(active.sum()) == ACTIVE_RULES,
            f"Stanje {state}: pogresan broj aktivnih pravila.",
        )

        require(
            np.array_equal(
                active.astype(np.int64),
                reference_specifications(
                    state
                ),
            ),
            f"Qiskit logicka tabela nije ispravna za stanje {state}.",
        )

        norm = float(
            np.linalg.norm(
                selected
            )
        )

        require(
            abs(
                norm * norm
                - ACTIVE_RULES / N_RULES
            ) < 1.0e-8,
            "Neispravna projekcija aktivnih specifikacija.",
        )

        selected[
            ~active
        ] = 0.0

        selected /= np.linalg.norm(
            selected
        )

        selector_amplitudes[state] = (
            selected
        )

        activation[state] = (
            active.astype(np.int64)
        )

        masks[state] = int(
            np.sum(
                RULE_BITS[active]
            )
        )

    require(
        np.all(
            activation.sum(axis=1)
            == ACTIVE_RULES
        ),
        "Tabela odluka nije potpuna.",
    )

    return LogicTable(
        circuit=circuit,
        activation=activation,
        masks=masks,
        selector_amplitudes=selector_amplitudes,
    )


# =============================================================================
# HISTORICAL RULE EVIDENCE
# =============================================================================
#
# Za svaki broj odvojeno čuvaju se:
#
# - broj opažanja kompletnog stanja
# - broj nastavaka sa pojavljivanjem
# - broj aktivacija pojedinačnog pravila
# - broj uspešnih nastavaka aktivnog pravila
#
# Svaka hipoteza ocenjuje se na prelazu:
#
# state(t) -> outcome(t+1)
#
# =============================================================================

def fit_evidence_memory(
    states,
    occupation,
    logic,
    history_end,
):

    require(
        2 <= history_end <= len(occupation),
        "Neispravna granica ucenja.",
    )

    source = states[
        :history_end - 1
    ]

    targets = occupation[
        1:history_end
    ].astype(np.float64)

    transitions = (
        history_end - 1
    )

    state_count = np.zeros(
        (
            N_NUMBERS,
            N_STATES,
        ),
        dtype=np.float64,
    )

    state_hits = np.zeros_like(
        state_count
    )

    for number in range(N_NUMBERS):

        state_count[number] = np.bincount(
            source[:, number],
            minlength=N_STATES,
        )

        state_hits[number] = np.bincount(
            source[:, number],
            weights=targets[:, number],
            minlength=N_STATES,
        )

    rule_count = (
        state_count @ logic.activation
    )

    rule_hits = (
        state_hits @ logic.activation
    )

    pooled_rule_count = rule_count.sum(
        axis=0
    )

    pooled_rule_hits = rule_hits.sum(
        axis=0
    )

    require(
        np.allclose(
            state_count.sum(axis=1),
            transitions,
        ),
        "Nisu obradjena sva stanja.",
    )

    require(
        np.allclose(
            rule_count.sum(axis=1),
            ACTIVE_RULES * transitions,
        ),
        "Nisu obradjene sve aktivacije pravila.",
    )

    require(
        np.all(state_hits <= state_count),
        "Broj pozitivnih ishoda je veci od podrske.",
    )

    require(
        np.all(rule_hits <= rule_count),
        "Neispravan broj pozitivnih aktivacija.",
    )

    # -------------------------------------------------------------------------
    # Učenje kolektivne specifikacije.
    #
    # Za svako pravilo r:
    #
    # observed = broj istorijskih sedmorki u kojima
    # svih sedam članova zadovoljava pravilo.
    #
    # expected = zbir kombinatornih izloženosti pravilu.
    # -------------------------------------------------------------------------

    active = logic.activation[
        source
    ]

    available_count = active.sum(
        axis=1
    )

    selected_count = np.einsum(
        "tnr,tn->tr",
        active,
        targets,
        optimize=True,
    )

    common_observed = np.sum(
        selected_count == DRAW_SIZE,
        axis=0,
    ).astype(np.float64)

    exposure_lookup = np.zeros(
        N_NUMBERS + 1,
        dtype=np.float64,
    )

    for size in range(
        DRAW_SIZE,
        N_NUMBERS + 1,
    ):

        exposure_lookup[size] = (
            math.comb(
                size,
                DRAW_SIZE,
            )
            / EXPECTED_COMBINATIONS
        )

    common_expected = exposure_lookup[
        available_count
    ].sum(axis=0)

    # Ograničeni kontrast između opažene i
    # kombinatorno dostupne zajedničke specifikacije.

    common_effect = (
        common_observed - common_expected
    ) / (
        common_observed
        + common_expected
        + 1.0
    )

    require(
        np.all(
            np.abs(common_effect) < 1.0
        ),
        "Neispravan kolektivni uticaj pravila.",
    )

    return EvidenceMemory(
        state_count=state_count,
        state_hits=state_hits,
        rule_count=rule_count,
        rule_hits=rule_hits,
        pooled_rule_count=pooled_rule_count,
        pooled_rule_hits=pooled_rule_hits,
        common_observed=common_observed,
        common_expected=common_expected,
        common_effect=common_effect,
        transitions=transitions,
    )


# =============================================================================
# ADAPTIVE RULE RELIABILITY
# =============================================================================
#
# Kategorije:
#
# 0 = prethodno neviđeno stanje
# 1 = retko stanje
# 2 = protivrečno stanje
# 3 = podržano stanje
#
# Neviđeno stanje koristi aktivna pojedinačna pravila.
# Retko stanje ima smanjen doprinos sopstvene evidencije.
# Protivrečno stanje zadržava suprotne kvantne faze.
#
# =============================================================================

def build_rule_amplitudes(
    memory,
    logic,
    memory_strength,
):

    require(
        memory_strength > 0.0,
        "Neispravna jacina memorije.",
    )

    global_count = float(
        memory.state_count.sum()
    )

    global_hits = float(
        memory.state_hits.sum()
    )

    require(
        global_count > 0.0,
        "Prazna istorijska memorija.",
    )

    global_rate = (
        global_hits / global_count
    )

    # Empirijska pouzdanost pravila na svim brojevima.

    pooled_rate = np.divide(
        memory.pooled_rule_hits,
        memory.pooled_rule_count,
        out=np.full(
            N_RULES,
            global_rate,
            dtype=np.float64,
        ),
        where=memory.pooled_rule_count > 0.0,
    )

    # Istorijski odziv pojedinačnog broja za svako pravilo.

    local_rule_rate = (
        memory.rule_hits
        + memory_strength
        * pooled_rate[None, :]
    ) / (
        memory.rule_count
        + memory_strength
    )

    # Pouzdanost se određuje iz stvarne podrške.

    reliability = np.sqrt(
        memory.rule_count
        / (
            memory.rule_count
            + memory_strength
        )
    )

    rule_contrast = (
        local_rule_rate
        - global_rate
    )

    rule_signals = (
        reliability
        * rule_contrast
    )

    # Referentna procena celog stanja iz njegovih
    # aktivnih pojedinačnih specifikacija.

    rule_reference = (
        local_rule_rate
        @ logic.activation.T
    ) / ACTIVE_RULES

    state_rate = (
        memory.state_hits
        + memory_strength
        * rule_reference
    ) / (
        memory.state_count
        + memory_strength
    )

    state_reliability = np.sqrt(
        memory.state_count
        / (
            memory.state_count
            + memory_strength
        )
    )

    state_signal = (
        state_reliability
        * (
            state_rate
            - global_rate
        )
    )

    # Aktivne specifikacije mogu davati
    # različite smerove prediktivnog dokaza.

    active = logic.activation[
        None,
        :,
        :,
    ].astype(bool)

    individual_signals = rule_signals[
        :,
        None,
        :,
    ]

    positive = np.any(
        active
        & (individual_signals > EPS),
        axis=2,
    )

    negative = np.any(
        active
        & (individual_signals < -EPS),
        axis=2,
    )

    conflict = (
        positive & negative
    )

    categories = np.full(
        (
            N_NUMBERS,
            N_STATES,
        ),
        3,
        dtype=np.int64,
    )

    categories[
        conflict
    ] = 2

    categories[
        memory.state_count < RARE_SUPPORT
    ] = 1

    categories[
        memory.state_count == 0
    ] = 0

    # Kombinovanje pojedinačnih pravila i
    # evidencije kompletnog stanja.

    combined = (
        individual_signals
        + state_signal[:, :, None]
    )

    # Kontinualna fazna reprezentacija dokaza.
    #
    # Suprotni prediktivni smerovi dobijaju
    # suprotne uglove na kvantnom registru.

    angles = np.arctan(
        8.0 * combined
    )

    # Aktivne amplitude direktno potiču iz
    # Qiskit logičkog orakla.

    selector = logic.selector_amplitudes[
        None,
        :,
        :,
    ]

    amplitudes = np.zeros(
        (
            N_NUMBERS,
            N_STATES,
            INTERFERENCE_DIM,
        ),
        dtype=np.complex128,
    )

    amplitudes[
        :,
        :,
        :N_RULES,
    ] = (
        selector
        * np.cos(
            angles / 2.0
        )
    )

    amplitudes[
        :,
        :,
        N_RULES:,
    ] = (
        selector
        * np.sin(
            angles / 2.0
        )
    )

    norms = np.sum(
        np.abs(amplitudes) ** 2,
        axis=2,
    )

    require(
        np.allclose(
            norms,
            1.0,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Amplitude pravila nisu normalizovane.",
    )

    check_finite(
        amplitudes,
        "Quantum specification amplitudes",
    )

    return amplitudes, categories


# =============================================================================
# QUANTUM SPECIFICATION INTERFERENCE
# =============================================================================
#
# q0, q1, q2 = indeks aktivnog pravila
# q3         = kvantna amplituda istorijskog dokaza
#
# Kontrolisane faze omogućavaju različite odnose između
# pojedinačnih specifikacija.
#
# Hadamardova transformacija povezuje sva aktivna pravila.
#
# =============================================================================

def build_interference_circuit(angle):

    circuit = QuantumCircuit(
        INTERFERENCE_QUBITS
    )

    circuit.cp(
        angle,
        0,
        3,
    )

    circuit.cp(
        -angle,
        1,
        3,
    )

    circuit.cp(
        0.5 * angle,
        2,
        3,
    )

    circuit.h(0)
    circuit.h(1)
    circuit.h(2)

    circuit.h(3)

    return circuit


def born_scores(probabilities):

    positive = probabilities[
        ...,
        0,
    ]

    negative = probabilities[
        ...,
        N_RULES,
    ]

    # Razlika konstruktivne i destruktivne
    # interferencije svih aktivnih pravila.

    coherent_difference = (
        positive - negative
    )

    # Ukupni odziv registra dokaza.

    evidence_difference = (
        probabilities[
            ...,
            :N_RULES,
        ].sum(axis=-1)
        - probabilities[
            ...,
            N_RULES:,
        ].sum(axis=-1)
    )

    scores = (
        0.5 * coherent_difference
        + 0.5 * evidence_difference
    )

    require(
        np.all(
            np.abs(scores)
            <= 1.0 + 1.0e-9
        ),
        "Kvantni skor pravila je izvan opsega.",
    )

    return scores


def compile_quantum_table(
    amplitudes,
    categories,
    angle,
):

    circuit = build_interference_circuit(
        angle
    )

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    check_unitary(
        operator,
        "Quantum specification interference",
    )

    flat = amplitudes.reshape(
        -1,
        INTERFERENCE_DIM,
    )

    evolved = (
        flat @ operator.T
    )

    probabilities = np.abs(
        evolved
    ) ** 2

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Qiskit interferencija nije normalizovana.",
    )

    scores = born_scores(
        probabilities
    ).reshape(
        N_NUMBERS,
        N_STATES,
    )

    check_finite(
        scores,
        "Quantum decision table",
    )

    return QuantumTable(
        amplitudes=amplitudes,
        scores=scores,
        categories=categories,
        circuit=circuit,
        operator=operator,
    )


def fit_quantum_table(
    memory,
    logic,
    parameters,
):

    amplitudes, categories = build_rule_amplitudes(
        memory,
        logic,
        parameters.memory_strength,
    )

    return compile_quantum_table(
        amplitudes,
        categories,
        parameters.interference_angle,
    )


# =============================================================================
# DIRECT QISKIT NEXT
# =============================================================================

def direct_qiskit_next(
    states,
    quantum_table,
):

    scores = np.empty(
        N_NUMBERS,
        dtype=np.float64,
    )

    for number in range(N_NUMBERS):

        state = int(
            states[number]
        )

        initial = Statevector(
            quantum_table.amplitudes[
                number,
                state,
            ]
        )

        evolved = initial.evolve(
            quantum_table.circuit
        )

        probabilities = np.abs(
            evolved.data
        ) ** 2

        require(
            abs(
                float(
                    probabilities.sum()
                ) - 1.0
            ) < 1.0e-9,
            "NEXT Qiskit stanje nije normalizovano.",
        )

        scores[number] = float(
            born_scores(
                probabilities
            )
        )

    cached = quantum_table.scores[
        NUMBER_INDICES,
        states,
    ]

    require(
        np.allclose(
            scores,
            cached,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Direktna Qiskit predikcija i tabela se razlikuju.",
    )

    return scores


# =============================================================================
# INDIVIDUAL QUANTUM MASSES
# =============================================================================

def quantum_weights(
    scores,
    power,
):

    scaled = (
        power * scores
    )

    scaled -= np.max(
        scaled,
        axis=-1,
        keepdims=True,
    )

    weights = np.exp(
        scaled
    )

    require(
        np.all(weights > 0.0),
        "Neispravne kvantne mase.",
    )

    check_finite(
        weights,
        "Quantum individual weights",
    )

    return weights


# =============================================================================
# COMMON SPECIFICATION INTERSECTION
# =============================================================================
#
# Svaki broj poseduje osmobitnu masku aktivnih pravila.
#
# Za sedmorku S:
#
# I(S) = mask_i1 AND mask_i2 AND ... AND mask_i7
#
# Kolektivni faktor:
#
# F(S) = 1 + gamma/4 * sum_(r in I(S)) effect_r
#
# Budući da svako stanje ima četiri aktivna pravila,
# njihov presek može sadržati najviše četiri pravila.
#
# Za |gamma| < 1 faktor ostaje strogo pozitivan.
#
# =============================================================================

def specification_factor_table(
    common_effect,
    coupling,
):

    require(
        abs(coupling) < 1.0,
        "Neispravna kolektivna sprega.",
    )

    factors = np.ones(
        1 << N_RULES,
        dtype=np.float64,
    )

    for mask in range(
        1 << N_RULES
    ):

        # Maske sa više od četiri aktivna pravila
        # ne mogu biti završni presek sedmorke.

        if mask.bit_count() > ACTIVE_RULES:
            continue

        effect = sum(
            common_effect[rule]
            for rule in range(N_RULES)
            if mask & (1 << rule)
        )

        factors[mask] = (
            1.0
            + coupling
            * effect
            / ACTIVE_RULES
        )

    require(
        np.all(factors > 0.0),
        "Neispravan faktor zajednickih pravila.",
    )

    return factors


def combination_mask(
    numbers,
    masks,
):

    intersection = ALL_RULES_MASK

    for number in numbers:

        intersection &= int(
            masks[number - 1]
        )

    return intersection


# =============================================================================
# EXACT JOINT DISTRIBUTION
# =============================================================================
#
# P(S) = F(S) * product_(i in S) w_i / Z
#
# Za pravilo r:
#
# A_r = skup kandidata koji zadovoljavaju pravilo r.
#
# Z = E7(w)
#     + gamma/4 * sum_r effect_r * E7(w restricted A_r)
#
# E7 je sedmi elementarni simetrični polinom.
#
# Ova dekompozicija daje egzaktnu normalizaciju
# bez enumeracije svih kombinacija pri validaciji.
#
# =============================================================================

def elementary_partition_batch(
    weights,
    required=DRAW_SIZE,
):

    require(
        weights.ndim == 2,
        "Neispravan oblik pojedinacnih masa.",
    )

    batch, size = weights.shape

    require(
        0 <= required <= size,
        "Neispravna kardinalnost.",
    )

    dp = np.zeros(
        (
            batch,
            required + 1,
        ),
        dtype=np.float64,
    )

    dp[:, 0] = 1.0

    for index in range(size):

        limit = min(
            index + 1,
            required,
        )

        if limit == 0:
            continue

        dp[
            :,
            1:limit + 1,
        ] += (
            weights[
                :,
                index,
            ][:, None]
            * dp[
                :,
                :limit,
            ].copy()
        )

    return dp[
        :,
        required,
    ]


def partition_components(
    weights,
    masks,
    common_effect,
    required=DRAW_SIZE,
):

    require(
        weights.shape == masks.shape,
        "Neuskladjene maske specifikacija.",
    )

    base = elementary_partition_batch(
        weights,
        required,
    )

    collective = np.zeros_like(
        base
    )

    for rule in range(N_RULES):

        active = (
            masks
            & (1 << rule)
        ) != 0

        restricted = (
            weights * active
        )

        local = elementary_partition_batch(
            restricted,
            required,
        )

        collective += (
            common_effect[rule]
            * local
            / ACTIVE_RULES
        )

    require(
        np.all(base > 0.0),
        "Nulta osnovna particija.",
    )

    tolerance = (
        1.0e-9
        * np.maximum(
            1.0,
            base,
        )
    )

    require(
        np.all(
            np.abs(collective)
            <= base + tolerance
        ),
        "Neispravna kolektivna masa specifikacija.",
    )

    check_finite(
        base,
        "Base specification partition",
    )

    check_finite(
        collective,
        "Collective specification partition",
    )

    return base, collective


def exact_partition(
    weights,
    masks,
    common_effect,
    coupling,
):

    base, collective = partition_components(
        weights,
        masks,
        common_effect,
    )

    normalization = (
        base + coupling * collective
    )

    require(
        np.all(normalization > 0.0),
        "Nulta zajednicka normalizacija.",
    )

    return normalization


# =============================================================================
# INDEPENDENT NORMALIZATION BY MASK DP
# =============================================================================
#
# Nezavisna provera koristi direktan presek maski.
#
# Stanje:
#
# (broj izabranih kandidata, presek aktivnih pravila)
#
# =============================================================================

def independent_partition(
    weights,
    masks,
    factors,
    required=DRAW_SIZE,
):

    current = {
        (0, ALL_RULES_MASK): 1.0
    }

    for index in range(len(weights)):

        following = dict(
            current
        )

        mask = int(
            masks[index]
        )

        for (
            count,
            intersection,
        ), mass in current.items():

            if count >= required:
                continue

            key = (
                count + 1,
                intersection & mask,
            )

            following[key] = (
                following.get(key, 0.0)
                + mass * weights[index]
            )

        current = following

    normalization = sum(
        mass * factors[intersection]
        for (
            count,
            intersection,
        ), mass in current.items()
        if count == required
    )

    require(
        np.isfinite(normalization)
        and normalization > 0.0,
        "Neispravna nezavisna normalizacija.",
    )

    return float(
        normalization
    )


# =============================================================================
# HISTORICAL TARGET MASKS
# =============================================================================

def target_intersections(
    masks,
    targets,
):

    require(
        masks.shape == targets.shape,
        "Neuskladjene ciljne maske.",
    )

    selected_masks = np.where(
        targets > 0,
        masks,
        ALL_RULES_MASK,
    )

    return np.bitwise_and.reduce(
        selected_masks,
        axis=1,
    )


# =============================================================================
# NEGATIVE LOG LIKELIHOOD
# =============================================================================

def evaluate_table(
    quantum_table,
    states,
    occupation,
    memory,
    logic,
    target_start,
    target_end,
    powers,
    couplings,
):

    require(
        1 <= target_start < target_end <= len(occupation),
        "Neispravna granica evaluacije.",
    )

    source = states[
        target_start - 1:
        target_end - 1
    ]

    targets = occupation[
        target_start:
        target_end
    ]

    scores = quantum_table.scores[
        NUMBER_INDICES[None, :],
        source,
    ]

    masks = logic.masks[
        source
    ]

    target_masks = target_intersections(
        masks,
        targets,
    )

    factor_tables = {
        coupling: specification_factor_table(
            memory.common_effect,
            coupling,
        )
        for coupling in couplings
    }

    results = {}

    for power in powers:

        weights = quantum_weights(
            scores,
            power,
        )

        base, collective = partition_components(
            weights,
            masks,
            memory.common_effect,
        )

        individual_log_mass = np.sum(
            np.log(weights)
            * targets,
            axis=1,
        )

        for coupling in couplings:

            factors = factor_tables[
                coupling
            ]

            normalization = (
                base
                + coupling * collective
            )

            require(
                np.all(normalization > 0.0),
                "Neispravna validaciona normalizacija.",
            )

            target_factors = factors[
                target_masks
            ]

            log_probability = (
                individual_log_mass
                + np.log(target_factors)
                - np.log(normalization)
            )

            check_finite(
                log_probability,
                "Joint log probability",
            )

            require(
                np.all(
                    log_probability <= 1.0e-8
                ),
                "Verovatnoca kombinacije veca je od jedan.",
            )

            results[
                (power, coupling)
            ] = float(
                -np.mean(log_probability)
            )

    return results


# =============================================================================
# CHRONOLOGICAL VALIDATION
# =============================================================================

def select_parameters(
    states,
    occupation,
    logic,
    train_end,
    validation_end,
):

    memory = fit_evidence_memory(
        states,
        occupation,
        logic,
        train_end,
    )

    best_nll = float("inf")
    best_parameters = None

    for memory_strength in MEMORY_STRENGTHS:

        amplitudes, categories = build_rule_amplitudes(
            memory,
            logic,
            memory_strength,
        )

        for angle in INTERFERENCE_ANGLES:

            quantum_table = compile_quantum_table(
                amplitudes,
                categories,
                angle,
            )

            results = evaluate_table(
                quantum_table,
                states,
                occupation,
                memory,
                logic,
                train_end,
                validation_end,
                QUANTUM_POWERS,
                SPECIFICATION_COUPLINGS,
            )

            for (
                power,
                coupling,
            ), nll in results.items():

                if nll < best_nll:

                    best_nll = nll

                    best_parameters = Parameters(
                        memory_strength=memory_strength,
                        interference_angle=angle,
                        quantum_power=power,
                        specification_coupling=coupling,
                    )

    require(
        best_parameters is not None
        and np.isfinite(best_nll),
        "Validacija nije pronasla ispravan model.",
    )

    return (
        best_parameters,
        best_nll,
    )


# =============================================================================
# EXACT GLOBAL MAP
# =============================================================================
#
# DP stanje:
#
# k = broj izabranih kandidata
# m = presek aktivnih specifikacija
# r = dužina trenutnog uzastopnog niza
#
# Za svako stanje čuva se najbolja dostupna log-masa.
#
# Konačni kolektivni faktor zavisi samo od maske m.
#
# =============================================================================

def update_best_state(
    table,
    key,
    score,
    selected,
):

    existing = table.get(
        key
    )

    if existing is None:

        table[key] = (
            score,
            selected,
        )

    elif score > existing[0]:

        table[key] = (
            score,
            selected,
        )

    elif (
        score == existing[0]
        and selected < existing[1]
    ):

        table[key] = (
            score,
            selected,
        )


def exact_global_map(
    weights,
    masks,
    factors,
    required=DRAW_SIZE,
    max_run=MAX_CONSECUTIVE,
):

    size = len(weights)

    require(
        len(masks) == size,
        "MAP: neispravne dimenzije maski.",
    )

    require(
        1 <= required <= size,
        "MAP: neispravna kardinalnost.",
    )

    require(
        np.all(weights > 0.0),
        "MAP: nepozitivne mase.",
    )

    log_weights = np.log(
        weights
    )

    log_factors = np.log(
        factors
    )

    current = {
        (
            0,
            ALL_RULES_MASK,
            0,
        ): (
            0.0,
            (),
        )
    }

    for index in range(size):

        number = index + 1

        remaining = (
            size - index - 1
        )

        mask = int(
            masks[index]
        )

        following = {}

        for (
            count,
            intersection,
            run,
        ), (
            score,
            selected,
        ) in current.items():

            # -------------------------------------------------------------
            # Kandidat nije izabran.
            # -------------------------------------------------------------

            if count + remaining >= required:

                key = (
                    count,
                    intersection,
                    0,
                )

                update_best_state(
                    following,
                    key,
                    score,
                    selected,
                )

            # -------------------------------------------------------------
            # Kandidat je izabran.
            # -------------------------------------------------------------

            if count >= required:
                continue

            if run >= max_run:
                continue

            next_count = (
                count + 1
            )

            if next_count + remaining < required:
                continue

            next_intersection = (
                intersection & mask
            )

            key = (
                next_count,
                next_intersection,
                run + 1,
            )

            update_best_state(
                following,
                key,
                float(
                    score + log_weights[index]
                ),
                selected + (number,),
            )

        require(
            len(following) > 0,
            "MAP nema raspolozivo stanje.",
        )

        current = following

    candidates = []

    for (
        count,
        intersection,
        run,
    ), (
        score,
        selected,
    ) in current.items():

        if count != required:
            continue

        full_score = (
            score
            + log_factors[intersection]
        )

        candidates.append(
            (
                float(full_score),
                selected,
                intersection,
            )
        )

    require(
        len(candidates) > 0,
        "Ne postoji dozvoljena NEXT kombinacija.",
    )

    best_score, numbers, intersection = min(
        candidates,
        key=lambda item: (
            -item[0],
            item[1],
        ),
    )

    return (
        numbers,
        best_score,
        intersection,
    )


# =============================================================================
# DIRECT COMBINATION MASS
# =============================================================================

def direct_log_mass(
    numbers,
    weights,
    masks,
    factors,
):

    intersection = combination_mask(
        numbers,
        masks,
    )

    log_mass = (
        sum(
            math.log(
                weights[number - 1]
            )
            for number in numbers
        )
        + math.log(
            factors[intersection]
        )
    )

    return float(
        log_mass
    )


# =============================================================================
# COMBINATION CHECKS
# =============================================================================

def longest_run(numbers):

    if not numbers:
        return 0

    current = 1
    longest = 1

    for previous, following in zip(
        numbers,
        numbers[1:],
    ):

        if following == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(numbers):

    require(
        len(numbers) == DRAW_SIZE,
        "NEXT nema sedam brojeva.",
    )

    require(
        len(set(numbers)) == DRAW_SIZE,
        "NEXT sadrzi duplikate.",
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N_NUMBERS,
        "NEXT je izvan dozvoljenog opsega.",
    )

    require(
        tuple(sorted(numbers)) == numbers,
        "NEXT nije uredjen.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "NEXT ima vise od cetiri uzastopna broja.",
    )


# =============================================================================
# NEXT PREDICTION
# =============================================================================

def predict_next(
    states,
    memory,
    logic,
    quantum_table,
    parameters,
):

    last_states = states[
        -1
    ]

    scores = direct_qiskit_next(
        last_states,
        quantum_table,
    )

    weights = quantum_weights(
        scores,
        parameters.quantum_power,
    )

    masks = logic.masks[
        last_states
    ].copy()

    categories = quantum_table.categories[
        NUMBER_INDICES,
        last_states,
    ].copy()

    coupling = (
        parameters.specification_coupling
    )

    factors = specification_factor_table(
        memory.common_effect,
        coupling,
    )

    # -------------------------------------------------------------------------
    # Dve nezavisne normalizacije.
    # -------------------------------------------------------------------------

    partition = float(
        exact_partition(
            weights[None, :],
            masks[None, :],
            memory.common_effect,
            coupling,
        )[0]
    )

    independent = independent_partition(
        weights,
        masks,
        factors,
    )

    require(
        math.isclose(
            partition,
            independent,
            rel_tol=1.0e-9,
            abs_tol=1.0e-8,
        ),
        "Nezavisne normalizacije se ne slazu.",
    )

    # -------------------------------------------------------------------------
    # Neograničeni maksimum.
    # -------------------------------------------------------------------------

    free_numbers, free_score, free_mask = (
        exact_global_map(
            weights,
            masks,
            factors,
            required=DRAW_SIZE,
            max_run=DRAW_SIZE,
        )
    )

    # -------------------------------------------------------------------------
    # Maksimum uz najviše četiri uzastopna broja.
    # -------------------------------------------------------------------------

    numbers, score, intersection = exact_global_map(
        weights,
        masks,
        factors,
        required=DRAW_SIZE,
        max_run=MAX_CONSECUTIVE,
    )

    verify_combination(
        numbers
    )

    require(
        score <= free_score + 1.0e-9,
        "Ograniceni maksimum je veci od neogranicenog.",
    )

    if longest_run(free_numbers) <= MAX_CONSECUTIVE:

        require(
            math.isclose(
                score,
                free_score,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Maksimum je promenjen bez aktivnog ogranicenja.",
        )

    direct_score = direct_log_mass(
        numbers,
        weights,
        masks,
        factors,
    )

    require(
        math.isclose(
            score,
            direct_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Direktna i MAP masa se razlikuju.",
    )

    direct_mask = combination_mask(
        numbers,
        masks,
    )

    require(
        intersection == direct_mask,
        "Neispravan presek specifikacija.",
    )

    log_probability = (
        score - math.log(partition)
    )

    require(
        np.isfinite(log_probability)
        and log_probability <= 1.0e-8,
        "Neispravna NEXT log-verovatnoca.",
    )

    if DETAILS:

        print(
            "Unseen states:",
            int(np.sum(categories == 0)),
        )

        print(
            "Rare states:",
            int(np.sum(categories == 1)),
        )

        print(
            "Conflicting states:",
            int(np.sum(categories == 2)),
        )

        print(
            "Supported states:",
            int(np.sum(categories == 3)),
        )

        print(
            "Shared specifications:",
            format(
                intersection,
                "08b",
            ),
        )

        print(
            "Exact partition:",
            partition,
        )

    return (
        numbers,
        scores,
        weights,
        masks,
        categories,
        log_probability,
        free_numbers,
    )


# =============================================================================
# CHRONOLOGICAL SPLIT
# =============================================================================

def chronological_boundaries(n):

    train_end = int(
        n * TRAIN_FRACTION
    )

    validation_end = int(
        n
        * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    require(
        12 < train_end < validation_end < n,
        "Neispravna hronoloska podela.",
    )

    return (
        train_end,
        validation_end,
    )


# =============================================================================
# PROCESS SINGLE CSV
# =============================================================================

def process_file(
    path,
    logic,
):

    draws = load_csv(
        path
    )

    occupation = encode_draws(
        draws
    )

    states = build_decision_states(
        occupation
    )

    n = len(draws)

    train_end, validation_end = (
        chronological_boundaries(
            n
        )
    )

    # -------------------------------------------------------------------------
    # 1. Hronološka validacija.
    # -------------------------------------------------------------------------

    parameters, validation_nll = select_parameters(
        states,
        occupation,
        logic,
        train_end,
        validation_end,
    )

    # -------------------------------------------------------------------------
    # 2. Nezavisni test sa zaključanim parametrima.
    # -------------------------------------------------------------------------

    test_memory = fit_evidence_memory(
        states,
        occupation,
        logic,
        validation_end,
    )

    test_table = fit_quantum_table(
        test_memory,
        logic,
        parameters,
    )

    test_results = evaluate_table(
        test_table,
        states,
        occupation,
        test_memory,
        logic,
        validation_end,
        n,
        (
            parameters.quantum_power,
        ),
        (
            parameters.specification_coupling,
        ),
    )

    test_nll = test_results[
        (
            parameters.quantum_power,
            parameters.specification_coupling,
        )
    ]

    require(
        np.isfinite(test_nll),
        f"{path.name}: neispravan TEST NLL.",
    )

    # -------------------------------------------------------------------------
    # 3. Završno učenje na svim istorijskim prelazima.
    # -------------------------------------------------------------------------

    final_memory = fit_evidence_memory(
        states,
        occupation,
        logic,
        n,
    )

    require(
        final_memory.transitions == n - 1,
        "Nisu obradjeni svi istorijski prelazi.",
    )

    final_table = fit_quantum_table(
        final_memory,
        logic,
        parameters,
    )

    # -------------------------------------------------------------------------
    # 4. NEXT.
    # -------------------------------------------------------------------------

    (
        numbers,
        scores,
        weights,
        masks,
        categories,
        log_probability,
        free_numbers,
    ) = predict_next(
        states,
        final_memory,
        logic,
        final_table,
        parameters,
    )

    if DETAILS:

        print()
        print(path.name)
        print("Kola:", n)
        print("Trening:", train_end)
        print("Validacija:", validation_end - train_end)
        print("Test:", n - validation_end)
        print("Prelazi:", final_memory.transitions)

        print(
            "Memory strength:",
            parameters.memory_strength,
        )

        print(
            "Interference angle:",
            parameters.interference_angle,
        )

        print(
            "Quantum power:",
            parameters.quantum_power,
        )

        print(
            "Specification coupling:",
            parameters.specification_coupling,
        )

        print(
            "Collective rule effects:",
            final_memory.common_effect,
        )

        print(
            "NEXT log P:",
            log_probability,
        )

        print(
            "Unconstrained MAP:",
            format_numbers(free_numbers),
        )

    return Result(
        filename=path.name,
        validation_nll=validation_nll,
        test_nll=test_nll,
        next_numbers=numbers,
        parameters=parameters,
        next_scores=scores.copy(),
        next_weights=weights.copy(),
        next_masks=masks.copy(),
        next_categories=categories.copy(),
        common_effect=final_memory.common_effect.copy(),
        next_log_probability=log_probability,
        unconstrained_next=free_numbers,
        history=draws.copy(),
    )


# =============================================================================
# INTERNAL CHECK: COMPLETE BOOLEAN TABLE
# =============================================================================

def check_logic_table(logic):

    for state in range(N_STATES):

        expected = reference_specifications(
            state
        )

        actual = logic.activation[
            state
        ]

        require(
            np.array_equal(
                actual,
                expected,
            ),
            "Neispravna logicka specifikacija.",
        )

        require(
            int(actual.sum()) == ACTIVE_RULES,
            "Pogresan broj aktivnih specifikacija.",
        )

        for rule in range(
            0,
            N_RULES,
            2,
        ):

            require(
                actual[rule]
                + actual[rule + 1]
                == 1,
                "Komplementarni par nije ispravan.",
            )

        require(
            int(
                logic.masks[state]
            ).bit_count() == ACTIVE_RULES,
            "Pogresna maska aktivnih specifikacija.",
        )


# =============================================================================
# INTERNAL CHECK: TEMPORAL CAUSALITY
# =============================================================================

def check_temporal_causality():

    occupation = np.zeros(
        (
            80,
            N_NUMBERS,
        ),
        dtype=np.int64,
    )

    for t in range(len(occupation)):

        indices = (
            7 * t
            + 5 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1

    full = build_decision_states(
        occupation
    )

    for cutoff in (
        1,
        3,
        8,
        12,
        25,
        47,
        70,
    ):

        partial = build_decision_states(
            occupation[:cutoff]
        )

        require(
            np.array_equal(
                partial,
                full[:cutoff],
            ),
            "Buduci podaci menjaju ranije stanje odluke.",
        )


# =============================================================================
# INTERNAL CHECK: QUANTUM INTERFERENCE
# =============================================================================

def check_quantum_interference(logic):

    circuit = build_interference_circuit(
        math.pi / 4.0
    )

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    check_unitary(
        operator,
        "Internal interference circuit",
    )

    for state in (
        0,
        1,
        7,
        13,
        29,
        47,
        63,
    ):

        selector = logic.selector_amplitudes[
            state
        ]

        angles = np.arange(
            N_RULES,
            dtype=np.float64,
        ) * 0.23

        amplitudes = np.concatenate(
            (
                selector
                * np.cos(angles / 2.0),
                selector
                * np.sin(angles / 2.0),
            )
        )

        direct = Statevector(
            amplitudes
        ).evolve(
            circuit
        ).data

        compiled = (
            operator @ amplitudes
        )

        require(
            np.allclose(
                direct,
                compiled,
                atol=1.0e-10,
                rtol=1.0e-10,
            ),
            "Qiskit operator i direktna evolucija se razlikuju.",
        )

        require(
            abs(
                float(
                    np.sum(
                        np.abs(direct) ** 2
                    )
                ) - 1.0
            ) < 1.0e-10,
            "Interferencija nije normalizovana.",
        )


# =============================================================================
# INTERNAL CHECK: UNSEEN AND RARE STATES
# =============================================================================

def check_edge_cases(logic):

    occupation = np.zeros(
        (
            40,
            N_NUMBERS,
        ),
        dtype=np.int64,
    )

    for t in range(len(occupation)):

        indices = (
            3 * t
            + 4 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1

    states = build_decision_states(
        occupation
    )

    memory = fit_evidence_memory(
        states,
        occupation,
        logic,
        len(occupation),
    )

    amplitudes, categories = build_rule_amplitudes(
        memory,
        logic,
        16.0,
    )

    unseen = (
        memory.state_count == 0
    )

    require(
        np.any(unseen),
        "Interni primer nema nevidjenih stanja.",
    )

    require(
        np.all(
            categories[unseen] == 0
        ),
        "Nevidjeno stanje nije prepoznato.",
    )

    rare = (
        (memory.state_count > 0)
        & (memory.state_count < RARE_SUPPORT)
    )

    require(
        np.all(
            categories[rare] == 1
        ),
        "Retko stanje nije prepoznato.",
    )

    require(
        np.allclose(
            np.sum(
                np.abs(amplitudes) ** 2,
                axis=2,
            ),
            1.0,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Granicna stanja nisu normalizovana.",
    )


# =============================================================================
# INTERNAL CHECK: EXACT NORMALIZATION AND GLOBAL MAP
# =============================================================================

def check_exact_distribution(logic):

    size = 12

    states = np.array(
        [
            0, 1, 3, 7,
            9, 13, 19, 23,
            32, 37, 45, 63,
        ],
        dtype=np.int64,
    )

    masks = logic.masks[
        states
    ]

    positions = np.arange(
        size,
        dtype=np.float64,
    )

    weights = (
        0.35
        + np.sin(
            0.37 * positions + 0.11
        ) ** 2
    )

    common_effect = np.array(
        [
            0.30,
            -0.15,
            0.47,
            -0.22,
            0.18,
            0.35,
            -0.41,
            0.29,
        ],
        dtype=np.float64,
    )

    for coupling in (
        -0.75,
        0.25,
        0.75,
    ):

        factors = specification_factor_table(
            common_effect,
            coupling,
        )

        partition = float(
            exact_partition(
                weights[None, :],
                masks[None, :],
                common_effect,
                coupling,
            )[0]
        )

        independent = independent_partition(
            weights,
            masks,
            factors,
        )

        brute_partition = 0.0

        brute_free = -np.inf
        brute_constrained = -np.inf

        for numbers in combinations(
            range(1, size + 1),
            DRAW_SIZE,
        ):

            score = direct_log_mass(
                numbers,
                weights,
                masks,
                factors,
            )

            brute_partition += math.exp(
                score
            )

            brute_free = max(
                brute_free,
                score,
            )

            if longest_run(numbers) <= MAX_CONSECUTIVE:

                brute_constrained = max(
                    brute_constrained,
                    score,
                )

        require(
            math.isclose(
                partition,
                brute_partition,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Polinomska particija nije ispravna.",
        )

        require(
            math.isclose(
                independent,
                brute_partition,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Nezavisna maska particije nije ispravna.",
        )

        numbers, score, intersection = exact_global_map(
            weights,
            masks,
            factors,
        )

        free_numbers, free_score, free_mask = (
            exact_global_map(
                weights,
                masks,
                factors,
                max_run=DRAW_SIZE,
            )
        )

        require(
            math.isclose(
                score,
                brute_constrained,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Ograniceni globalni MAP nije ispravan.",
        )

        require(
            math.isclose(
                free_score,
                brute_free,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Neograniceni globalni MAP nije ispravan.",
        )

        require(
            intersection == combination_mask(
                numbers,
                masks,
            ),
            "Neispravan zavrsni presek pravila.",
        )


# =============================================================================
# INTERNAL CHECK: BOUNDARY CASES
# =============================================================================

def check_boundary_cases(logic):

    size = 12

    weights = np.ones(
        size,
        dtype=np.float64,
    )

    masks = np.full(
        size,
        int(logic.masks[0]),
        dtype=np.int64,
    )

    effects = np.zeros(
        N_RULES,
        dtype=np.float64,
    )

    factors = specification_factor_table(
        effects,
        0.75,
    )

    partition = float(
        exact_partition(
            weights[None, :],
            masks[None, :],
            effects,
            0.75,
        )[0]
    )

    require(
        math.isclose(
            partition,
            float(
                math.comb(
                    size,
                    DRAW_SIZE,
                )
            ),
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Granicna normalizacija nije ispravna.",
    )

    # Namerno favorizovana nedozvoljena kombinacija.

    strong = np.ones(
        size,
        dtype=np.float64,
    )

    strong[:7] = 3.0

    free_numbers, free_score, free_mask = (
        exact_global_map(
            strong,
            masks,
            factors,
            max_run=DRAW_SIZE,
        )
    )

    require(
        free_numbers == (
            1, 2, 3, 4, 5, 6, 7
        ),
        "Pogresan neograniceni granicni maksimum.",
    )

    numbers, score, intersection = (
        exact_global_map(
            strong,
            masks,
            factors,
        )
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "Prekrseno ogranicenje uzastopnih brojeva.",
    )

    require(
        math.isclose(
            score,
            6.0 * math.log(3.0),
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Pogresan ograniceni granicni maksimum.",
    )


def run_internal_checks(logic):

    check_logic_table(
        logic
    )

    check_temporal_causality()

    check_quantum_interference(
        logic
    )

    check_edge_cases(
        logic
    )

    check_exact_distribution(
        logic
    )

    check_boundary_cases(
        logic
    )


# =============================================================================
# DUPLICATE NEXT DIAGNOSTICS
# =============================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.history,
            second.history,
        )

        score_difference = float(
            np.max(
                np.abs(
                    first.next_scores
                    - second.next_scores
                )
            )
        )

        weight_difference = float(
            np.max(
                np.abs(
                    first.next_weights
                    - second.next_weights
                )
            )
        )

        same_masks = np.array_equal(
            first.next_masks,
            second.next_masks,
        )

        first_effect = (
            first.parameters.specification_coupling
            * first.common_effect
        )

        second_effect = (
            second.parameters.specification_coupling
            * second.common_effect
        )

        effect_difference = float(
            np.max(
                np.abs(
                    first_effect
                    - second_effect
                )
            )
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if same_history:

            print("Ulazne istorije su identicne.")

        elif (
            score_difference < 1.0e-11
            and weight_difference < 1.0e-11
            and effect_difference < 1.0e-11
            and same_masks
        ):

            print("Razlicite istorije daju isti izlaz modela.")
            print("Proveriti degeneraciju tabele odluka.")

        elif (
            weight_difference < 1.0e-11
            and effect_difference < 1.0e-11
            and same_masks
        ):

            print("Razliciti kvantni skorovi daju iste mase.")

        else:

            print("Razlicite kvantne mase ili specifikacije.")
            print("Zajednicki MAP maksimum.")

        if DETAILS:

            print(
                "Score difference:",
                score_difference,
            )

            print(
                "Weight difference:",
                weight_difference,
            )

            print(
                "Effect difference:",
                effect_difference,
            )

            print(
                "Same specification masks:",
                same_masks,
            )


# =============================================================================
# OUTPUT
# =============================================================================

def format_numbers(numbers):

    return " ".join(
        f"{number:02d}"
        for number in numbers
    )


def print_header():

    print("=" * 66)
    print("Quantum Decision Tables Specification V1")
    print("64 Decision States | 8 Boolean Specifications")
    print("Qiskit 10-Qubit Logic | 4-Qubit Interference")
    print("Common Rule Intersection | Exact Global MAP")
    print("=" * 66)


def print_result(result):

    print()

    print(result.filename)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.next_numbers)}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_header()

    require(
        len(FILES) == 3,
        "Potrebna su tacno tri CSV fajla.",
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje moraju biti razlicite.",
    )

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV nije pronadjen: {path}"
            )

    logic = build_quantum_logic_table()

    run_internal_checks(
        logic
    )

    results = []

    for path in FILES:

        result = process_file(
            path,
            logic,
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Decision Tables Specification V1
64 Decision States | 8 Boolean Specifications
Qiskit 10-Qubit Logic | 4-Qubit Interference
Common Rule Intersection | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54819695
TEST       | NLL 16.54935543
NEXT       | 01 14 17 22 27 28 39

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54515957
TEST       | NLL 16.55083320
NEXT       | 15 17 20 24 28 34 37

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54724946
TEST       | NLL 16.55088218
NEXT       | 02 04 05 12 18 23 32

==================================================================
"""



"""
Eksplicitnog modelovanja graničnih slučajeva i kombinovanja pravila.

Za moj NEXT:
- Formiranje tabele istorijskih stanja svakog broja.
- Posebno modelovanje retkih, protivrečnih i prethodno neviđenih stanja.
- Učenje pouzdanosti pojedinačnih pravila iz istorijskih prelaza.
- Kvantna realizacija logičkih operacija AND, OR i NOT.
- Qiskit interferencija između aktivnih pravila.
- Zajednička prediktivna raspodela sedmorke.
Pravila neće unapred određivati koje brojeve treba izabrati ili odbaciti. 
Njihov prediktivni doprinos učiće se iz podataka.

Pravila za isporuku i postavljanje odvojene grane za retka, protivrečna i neviđena stanja.


- 64 moguća istorijska stanja svakog broja.
- Osam logičkih specifikacija sa AND, OR i NOT operacijama.
- Qiskit logičko kolo sa 10 kubita.
- Posebno interferencijsko kolo sa 4 kubita.
- Adaptivna pouzdanost pravila i obrada graničnih slučajeva.
- Zajednička raspodela zasnovana na preseku aktivnih pravila sedmorke.
- Egzaktna normalizacija i globalni MAP.

Bez klasičnog ML regresora. 
Qiskit određuje aktivna pravila i njihove prediktivne interferencije.


Zajednička masa sedmorke zavisi od logičkog preseka specifikacija svih sedam kandidata. 
Pojedinačni kvantni skorovi sami ne određuju konačnu kombinaciju.

Ugrađene su provere svih 64 logičkih stanja, neviđenih i retkih slučajeva, Qiskit interferencije, vremenske kauzalnosti, dve nezavisne normalizacije i globalnog maksimuma.

Šest predikata predstavlja projektnu odluku ove verzije. 
Njihova pouzdanost i kolektivni doprinos procenjuju se iz istorije svakog CSV-a zasebno.
"""
