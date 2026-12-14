//! Vectors generated with NumPy 2.5.5 (`np.random.SeedSequence`, `PCG64`).

use ldlt_numrust::{SeedSequence, PCG64};

const W32: &[(u64, [u32; 8])] = &[
    (
        0,
        [
            2968811710, 3677149159, 745650761, 2884920346, 2642120001, 549907821, 574372308,
            742431198,
        ],
    ),
    (
        1,
        [
            1835504127, 1731038949, 1320224556, 2330041505, 321059914, 1226144109, 2879408573,
            3503041500,
        ],
    ),
    (
        42,
        [
            3444837047, 2669555309, 2046530742, 3581440988, 1691623607, 2099784219, 1184028159,
            862288241,
        ],
    ),
    (
        1234,
        [
            2906597030, 1602421836, 216676975, 2698621808, 507409703, 2825158027, 3613074,
            1752862323,
        ],
    ),
    (
        9_223_372_036_854_775_808,
        [
            1456039178, 3546341345, 3045963991, 1829138965, 319256964, 3103257654, 3621021,
            2855190621,
        ],
    ),
    (
        u64::MAX,
        [
            2458692877, 2931597649, 2251873402, 295448644, 1508262567, 465245526, 3905202422,
            2808812003,
        ],
    ),
];

const W64: &[(u64, [u64; 4])] = &[
    (
        0,
        [
            15793235383387715774,
            12390638538380655177,
            2361836109651742017,
            3188717715514472916,
        ],
    ),
    (
        42,
        [
            11465652750463011511,
            15382171918060459190,
            9018504550953525431,
            3703499796004394495,
        ],
    ),
];

#[test]
fn seed_sequence_u32_matches_numpy() {
    for &(seed, expected) in W32 {
        let ss = SeedSequence::<4>::from_u64(seed).unwrap();
        let mut out = [0u32; 8];
        ss.generate_state_u32(&mut out);
        assert_eq!(out, expected, "seed {seed}");
    }
}

#[test]
fn seed_sequence_u64_matches_numpy() {
    for &(seed, expected) in W64 {
        let ss = SeedSequence::<4>::from_u64(seed).unwrap();
        let mut out = [0u64; 4];
        ss.generate_state_u64(&mut out);
        assert_eq!(out, expected, "seed {seed}");
    }
}

#[test]
fn seed_sequence_u128_matches_numpy() {
    let cases: &[(u128, [u64; 4])] = &[
        (
            u128::MAX,
            [
                9481509295970325001,
                9565895737977981635,
                15221915858445592641,
                12233501150519241634,
            ],
        ),
        (
            18_446_744_073_709_551_623,
            [
                11461652373557861988,
                5898120916478966161,
                15934579797675394215,
                15245416949482214589,
            ],
        ),
    ];
    for &(seed, expected) in cases {
        let ss = SeedSequence::<4>::from_u128(seed).unwrap();
        let mut out = [0u64; 4];
        ss.generate_state_u64(&mut out);
        assert_eq!(out, expected, "seed {seed}");
    }
}

#[test]
fn seed_sequence_pool_for_zero() {
    let ss = SeedSequence::<4>::from_u64(0).unwrap();
    let mut out = [0u32; 4];
    ss.generate_state_u32(&mut out);
    assert_eq!(out, [2968811710, 3677149159, 745650761, 2884920346]);
}

#[test]
fn seed_sequence_spawn_and_manual_spawn_key() {
    // SeedSequence(1234).spawn(3)[i].generate_state(4, np.uint64)
    let children: [[u64; 4]; 3] = [
        [
            4985326416798289662,
            9554006706359679250,
            13128309198251491049,
            7730331571151644189,
        ],
        [
            12340588001632913040,
            9079974941787446367,
            11952120459390474322,
            2387970941920996872,
        ],
        [
            11974179010659513506,
            2119229229108960448,
            12871148772667551891,
            12632461405251572736,
        ],
    ];
    for (i, expected) in children.iter().enumerate() {
        let ss = SeedSequence::<4>::from_u128_with_spawn(1234, &[i as u32]).unwrap();
        let mut out = [0u64; 4];
        ss.generate_state_u64(&mut out);
        assert_eq!(&out, expected, "child {i}");
    }

    // SeedSequence(42, spawn_key=(1, 2)).generate_state(4, np.uint64)
    let ss = SeedSequence::<4>::from_u128_with_spawn(42, &[1, 2]).unwrap();
    let mut out = [0u64; 4];
    ss.generate_state_u64(&mut out);
    assert_eq!(
        out,
        [
            16202474290889111654,
            13220295079852840743,
            6951136323177239173,
            18128038192051100421
        ]
    );
}

#[test]
fn seed_sequence_multiword_and_large_entropy() {
    // SeedSequence([1, 2, 3]).generate_state(8)
    let ss = SeedSequence::<4>::from_entropy_values(&[1, 2, 3]).unwrap();
    let mut out = [0u32; 8];
    ss.generate_state_u32(&mut out);
    assert_eq!(
        out,
        [
            3822189696, 3026158655, 540542919, 1119972918, 171197509, 284685159, 4103278476,
            2559395354
        ]
    );

    // SeedSequence(2**256 + 12345).generate_state(8), little-endian words.
    let mut words = [0u32; 9];
    words[0] = 12345;
    words[8] = 1;
    let ss = SeedSequence::<4>::from_words(&words, &[]).unwrap();
    ss.generate_state_u32(&mut out);
    assert_eq!(
        out,
        [
            2289285084, 78024801, 1687351184, 1111228232, 110045184, 2987935455, 2941709348,
            1527281115
        ]
    );
}

#[test]
fn pcg64_matches_numpy_state_and_raw_streams() {
    let cases: &[(u64, &str, &str, [u64; 5])] = &[
        (
            0,
            "0x1aa1b5345996452d09585eb7a69561e3",
            "0x418ddadb3af71a82588133bc447873a9",
            [
                0xa30febcfd9c2825f,
                0x4510bdf882d9d721,
                0x0a7d3da94ecde8b8,
                0x043b27b61342f01d,
                0xd0327a782cde513b,
            ],
        ),
        (
            1,
            "0x9c5b484bfedb756c2a6e7d6f320fbc7e",
            "0x922af2da2645f895a19857b95740937b",
            [
                0x8306bdf37922e4ff,
                0xf35196bbc152a866,
                0x24e7a4f608ec18cd,
                0xf2dab0aed2ac6fd2,
                0x4fd42fa03fcd72a9,
            ],
        ),
        (
            42,
            "0xcea44f6798798f2aacbc7c9d68860ac8",
            "0xfa505436c9a8416e66caf2e28d25abff",
            [
                0xc621fbcd16d92688,
                0x705a5661a791ffc1,
                0xdbcd12c26eda1624,
                0xb286b60e1600888d,
                0x181c01b5339381eb,
            ],
        ),
        (
            1234,
            "0x160ad84006fe21eaf69b873d9fe45409",
            "0x50c8fb163c7cea4ed0f51ce6006e4325",
            [
                0xfa08fef3fab6bbba,
                0x615481f7fce9ac81,
                0xec59dd7c2bde3cb4,
                0x42fe46521ada3e8e,
                0x51b0584623871e84,
            ],
        ),
    ];
    for &(seed, state_s, inc_s, expected_raw) in cases {
        let mut rng = PCG64::new(seed);
        assert_eq!(
            rng.state(),
            u128::from_str_radix(&state_s[2..], 16).unwrap()
        );
        assert_eq!(rng.inc(), u128::from_str_radix(&inc_s[2..], 16).unwrap());
        for (i, expected) in expected_raw.iter().enumerate() {
            assert_eq!(rng.next_u64(), *expected, "seed {seed} raw {i}");
        }
    }
}

#[test]
fn pcg64_next_u32_pairs_match_c_layout() {
    // pcg64_next32 returns low 32 bits of a 64-bit draw, then caches the high
    // 32 bits for the next call.
    let mut rng = PCG64::new(0);
    let expected_raw = [
        0xa30febcfd9c2825fu64,
        0x4510bdf882d9d721,
        0x0a7d3da94ecde8b8,
        0x043b27b61342f01d,
    ];
    for raw in expected_raw {
        assert_eq!(rng.next_u32(), raw as u32);
        assert!(rng.has_uint32());
        assert_eq!(rng.uinteger() as u64, raw >> 32);
        assert_eq!(rng.next_u32(), (raw >> 32) as u32);
        assert!(!rng.has_uint32());
    }
}

#[test]
fn integers_u64_matches_numpy() {
    // np.random.default_rng(seed).integers(low, high, size, dtype=np.uint64)
    let cases: &[(u64, u64, u128, &[u64])] = &[
        (
            0,
            1,
            2_147_483_647,
            &[
                1826701614, 1367864807, 1097657232, 579362556, 661058652, 87989973, 161576975,
                35492827,
            ],
        ),
        (
            1,
            1,
            2_147_483_647,
            &[
                1016164991, 1099128569, 1621709874, 2041105244, 74845287, 309580411, 1767258088,
                2037209174,
            ],
        ),
        (
            42,
            1,
            2_147_483_647,
            &[
                191664964, 1662057957, 1405681632, 942484272, 929893138, 1843824992, 184566855,
                1497586438,
            ],
        ),
        // width > u32::MAX -> Lemire64 path
        (
            7,
            1,
            (1u128 << 33) + 123,
            &[5369529249, 7707007975, 6663089438, 1934515060],
        ),
        // width == u32::MAX -> next_u32 direct path
        (
            3,
            0,
            1u128 << 32,
            &[3485385464, 367860371, 770692085, 1017093381],
        ),
        // high == 2^64, nonzero low
        (
            9,
            10,
            1u128 << 64,
            &[
                16053264345985615650,
                5290843651973776423,
                11126119562532529089,
                14342972236214999802,
            ],
        ),
        // range of one value consumes no random bits
        (5, 5, 6, &[5, 5, 5, 5]),
        // width == u64::MAX -> next_u64 direct path
        (
            0,
            0,
            1u128 << 64,
            &[
                11749869230777074271,
                4976686463289251617,
                755828109848996024,
                304881062738325533,
            ],
        ),
        // large low and high -> Lemire64 path
        (
            123,
            1u64 << 40,
            (1u128 << 63) + 7,
            &[
                6293585444036500455,
                496412320150248186,
                2032461945799165539,
                1700530699975070914,
            ],
        ),
    ];
    for &(seed, low, high, expected) in cases {
        let mut rng = PCG64::new(seed);
        let mut out = [0u64; 8];
        let out = &mut out[..expected.len()];
        rng.integers_u64(low, high, out, false).unwrap();
        assert_eq!(out, expected, "seed={seed} low={low} high={high}");
    }
}

#[test]
fn integers_u64_rejects_invalid_ranges() {
    use ldlt_numrust::BoundedError;
    let mut rng = PCG64::new(0);
    let mut out = [0u64; 1];
    assert_eq!(
        rng.integers_u64(5, 5, &mut out, false),
        Err(BoundedError::EmptyRange)
    );
    assert_eq!(
        rng.integers_u64(10, 9, &mut out, false),
        Err(BoundedError::EmptyRange)
    );
    assert_eq!(
        rng.integers_u64(0, (1u128 << 64) + 1, &mut out, false),
        Err(BoundedError::HighTooLarge)
    );
}

#[test]
fn pcg64_advance_matches_numpy() {
    let mut rng = PCG64::new(42);
    rng.advance(123_456_789_012_345_678_901_234_567_890);
    assert_eq!(rng.state(), 0x0f4a6127a162024521c8a51f70b9d592);
    assert_eq!(rng.next_u64(), 0xcdd510a09a929efe);
    assert_eq!(rng.next_u64(), 0x9e54dd93c54fc8ba);
    assert_eq!(rng.next_u64(), 0xd509eaa52aff0af7);
}
