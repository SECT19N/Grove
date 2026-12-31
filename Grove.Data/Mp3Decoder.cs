using System.Buffers.Binary;
using System.Runtime.Intrinsics;

namespace Grove.Data;

/// <summary>Unpacks MP3 files (MPEG 1, 2 and 2.5, Layer III). MP3 stores how strong each pitch is, and leaves out what people hardly hear.</summary>
/// <remarks>Ported from minimp3, https://github.com/lieff/minimp3, commit 928adbca79502dbeb4cd6dc8194c31c36228e221, which its authors gave to the public domain (CC0 1.0). The search for frames, the tags and the treatment of damage are Grove's own.</remarks>
sealed class Mp3Decoder {
    const string Damaged = "The MP3 file is damaged or holds no sound.";
    const int HeaderSize = 4, LargestFreeFrame = 2304, LargestReservoir = 511, SearchLength = 1 << 16, FramesToCheck = 3, FreeTries = 1000, GranuleSize = 576, BandCount = 32, LinesPerBand = 18;
    const int ShortBlock = 2, StopBlock = 3, FilterMemory = 15 * 64;

    /// <summary>Part of the delay that every decoder adds, in samples.</summary>
    const int DecoderDelay = 529;

    /// <summary>Widths of the bands of long blocks, for each sample rate.</summary>
    internal static readonly byte[][] LongBands = [
        [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
        [12, 12, 12, 12, 12, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 76, 90, 2, 2, 2, 2, 2],
        [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
        [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 18, 22, 26, 32, 38, 46, 54, 62, 70, 76, 36],
        [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
        [4, 4, 4, 4, 4, 4, 6, 6, 8, 8, 10, 12, 16, 20, 24, 28, 34, 42, 50, 54, 76, 158],
        [4, 4, 4, 4, 4, 4, 6, 6, 6, 8, 10, 12, 16, 18, 22, 28, 34, 40, 46, 54, 54, 192],
        [4, 4, 4, 4, 4, 4, 6, 6, 8, 10, 12, 16, 20, 24, 30, 38, 46, 56, 68, 84, 102, 26]
    ];

    /// <summary>Widths of the bands of short blocks. Each stands three times, once for each of the three blocks.</summary>
    internal static readonly byte[][] ShortBands = [
        [4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14, 14, 18, 18, 18, 24, 24, 24, 30, 30, 30, 40, 40, 40, 18, 18, 18],
        [8, 8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 16, 16, 16, 20, 20, 20, 24, 24, 24, 28, 28, 28, 36, 36, 36, 2, 2, 2, 2, 2, 2, 2, 2, 2, 26, 26, 26],
        [4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 8, 8, 8, 10, 10, 10, 14, 14, 14, 18, 18, 18, 26, 26, 26, 32, 32, 32, 42, 42, 42, 18, 18, 18],
        [4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14, 14, 18, 18, 18, 24, 24, 24, 32, 32, 32, 44, 44, 44, 12, 12, 12],
        [4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14, 14, 18, 18, 18, 24, 24, 24, 30, 30, 30, 40, 40, 40, 18, 18, 18],
        [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14, 14, 18, 18, 18, 22, 22, 22, 30, 30, 30, 56, 56, 56],
        [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 10, 10, 10, 12, 12, 12, 14, 14, 14, 16, 16, 16, 20, 20, 20, 26, 26, 26, 66, 66, 66],
        [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 8, 8, 8, 12, 12, 12, 16, 16, 16, 20, 20, 20, 26, 26, 26, 34, 34, 34, 42, 42, 42, 12, 12, 12]
    ];

    /// <summary>Bands of mixed blocks: long ones for the low pitches, short ones above.</summary>
    internal static readonly byte[][] MixedBands = [
        [6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14, 14, 18, 18, 18, 24, 24, 24, 30, 30, 30, 40, 40, 40, 18, 18, 18],
        [12, 12, 12, 12, 12, 12, 12, 12, 12, 16, 16, 16, 20, 20, 20, 24, 24, 24, 28, 28, 28, 36, 36, 36, 2, 2, 2, 2, 2, 2, 2, 2, 2, 26, 26, 26],
        [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 10, 10, 10, 14, 14, 14, 18, 18, 18, 26, 26, 26, 32, 32, 32, 42, 42, 42, 18, 18, 18],
        [6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14, 14, 18, 18, 18, 24, 24, 24, 32, 32, 32, 44, 44, 44, 12, 12, 12],
        [6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14, 14, 18, 18, 18, 24, 24, 24, 30, 30, 30, 40, 40, 40, 18, 18, 18],
        [4, 4, 4, 4, 4, 4, 6, 6, 4, 4, 4, 6, 6, 6, 8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14, 14, 18, 18, 18, 22, 22, 22, 30, 30, 30, 56, 56, 56],
        [4, 4, 4, 4, 4, 4, 6, 6, 4, 4, 4, 6, 6, 6, 6, 6, 6, 10, 10, 10, 12, 12, 12, 14, 14, 14, 16, 16, 16, 20, 20, 20, 26, 26, 26, 66, 66, 66],
        [4, 4, 4, 4, 4, 4, 6, 6, 4, 4, 4, 6, 6, 6, 8, 8, 8, 12, 12, 12, 16, 16, 16, 20, 20, 20, 26, 26, 26, 34, 34, 34, 42, 42, 42, 12, 12, 12]
    ];

    /// <summary>Half of the window of the last filter, times 65536, in the order in which it is used.</summary>
    internal static readonly float[] Window = [
        -1, 26, -31, 208, 218, 401, -519, 2063, 2000, 4788, -5517, 7134, 5959, 35640, -39336, 74992, -1, 24, -35, 202, 222, 347, -581, 2080, 1952, 4425, -5879, 7640, 5288, 33791, -41176,
        74856, -1, 21, -38, 196, 225, 294, -645, 2087, 1893, 4063, -6237, 8092, 4561, 31947, -43006, 74630, -1, 19, -41, 190, 227, 244, -711, 2085, 1822, 3705, -6589, 8492, 3776, 30112,
        -44821, 74313, -1, 17, -45, 183, 228, 197, -779, 2075, 1739, 3351, -6935, 8840, 2935, 28289, -46617, 73908, -1, 16, -49, 176, 228, 153, -848, 2057, 1644, 3004, -7271, 9139, 2037,
        26482, -48390, 73415, -2, 14, -53, 169, 227, 111, -919, 2032, 1535, 2663, -7597, 9389, 1082, 24694, -50137, 72835, -2, 13, -58, 161, 224, 72, -991, 2001, 1414, 2330, -7910, 9592,
        70, 22929, -51853, 72169, -2, 11, -63, 154, 221, 36, -1064, 1962, 1280, 2006, -8209, 9750, -998, 21189, -53534, 71420, -2, 10, -68, 147, 215, 2, -1137, 1919, 1131, 1692, -8491,
        9863, -2122, 19478, -55178, 70590, -3, 9, -73, 139, 208, -29, -1210, 1870, 970, 1388, -8755, 9935, -3300, 17799, -56778, 69679, -3, 8, -79, 132, 200, -57, -1283, 1817, 794, 1095,
        -8998, 9966, -4533, 16155, -58333, 68692, -4, 7, -85, 125, 189, -83, -1356, 1759, 605, 814, -9219, 9959, -5818, 14548, -59838, 67629, -4, 7, -91, 117, 177, -106, -1428, 1698, 402,
        545, -9416, 9916, -7154, 12980, -61289, 66494, -5, 6, -97, 111, 163, -127, -1498, 1634, 185, 288, -9585, 9838, -8540, 11455, -62684, 65290
    ];

    /// <summary>The Huffman codes for pairs. An entry holds the length of the code and both values, or, if negative, the place and the width of a further table.</summary>
    internal static readonly short[] PairCodes = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 785, 785, 785, 785, 784, 784, 784, 784, 513, 513, 513, 513, 513, 513, 513, 513, 256,
        256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, -255, 1313, 1298, 1282, 785, 785, 785, 785, 784, 784, 784, 784, 769, 769, 769, 769, 256, 256, 256, 256,
        256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 290, 288, -255, 1313, 1298, 1282, 769, 769, 769, 769, 529, 529, 529, 529, 529, 529, 529, 529, 528, 528, 528, 528, 528,
        528, 528, 528, 512, 512, 512, 512, 512, 512, 512, 512, 290, 288, -253, -318, -351, -367, 785, 785, 785, 785, 784, 784, 784, 784, 769, 769, 769, 769, 256, 256, 256, 256, 256, 256,
        256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 819, 818, 547, 547, 275, 275, 275, 275, 561, 560, 515, 546, 289, 274, 288, 258, -254, -287, 1329, 1299, 1314, 1312, 1057, 1057,
        1042, 1042, 1026, 1026, 784, 784, 784, 784, 529, 529, 529, 529, 529, 529, 529, 529, 769, 769, 769, 769, 768, 768, 768, 768, 563, 560, 306, 306, 291, 259, -252, -413, -477, -542,
        1298, -575, 1041, 1041, 784, 784, 784, 784, 769, 769, 769, 769, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, -383, -399, 1107, 1092, 1106, 1061,
        849, 849, 789, 789, 1104, 1091, 773, 773, 1076, 1075, 341, 340, 325, 309, 834, 804, 577, 577, 532, 532, 516, 516, 832, 818, 803, 816, 561, 561, 531, 531, 515, 546, 289, 289, 288,
        258, -252, -429, -493, -559, 1057, 1057, 1042, 1042, 529, 529, 529, 529, 529, 529, 529, 529, 784, 784, 784, 784, 769, 769, 769, 769, 512, 512, 512, 512, 512, 512, 512, 512, -382,
        1077, -415, 1106, 1061, 1104, 849, 849, 789, 789, 1091, 1076, 1029, 1075, 834, 834, 597, 581, 340, 340, 339, 324, 804, 833, 532, 532, 832, 772, 818, 803, 817, 787, 816, 771, 290,
        290, 290, 290, 288, 258, -253, -349, -414, -447, -463, 1329, 1299, -479, 1314, 1312, 1057, 1057, 1042, 1042, 1026, 1026, 785, 785, 785, 785, 784, 784, 784, 784, 769, 769, 769, 769,
        768, 768, 768, 768, -319, 851, 821, -335, 836, 850, 805, 849, 341, 340, 325, 336, 533, 533, 579, 579, 564, 564, 773, 832, 578, 548, 563, 516, 321, 276, 306, 291, 304, 259, -251,
        -572, -733, -830, -863, -879, 1041, 1041, 784, 784, 784, 784, 769, 769, 769, 769, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, -511, -527, -543,
        1396, 1351, 1381, 1366, 1395, 1335, 1380, -559, 1334, 1138, 1138, 1063, 1063, 1350, 1392, 1031, 1031, 1062, 1062, 1364, 1363, 1120, 1120, 1333, 1348, 881, 881, 881, 881, 375, 374,
        359, 373, 343, 358, 341, 325, 791, 791, 1123, 1122, -703, 1105, 1045, -719, 865, 865, 790, 790, 774, 774, 1104, 1029, 338, 293, 323, 308, -799, -815, 833, 788, 772, 818, 803, 816,
        322, 292, 307, 320, 561, 531, 515, 546, 289, 274, 288, 258, -251, -525, -605, -685, -765, -831, -846, 1298, 1057, 1057, 1312, 1282, 785, 785, 785, 785, 784, 784, 784, 784, 769, 769,
        769, 769, 512, 512, 512, 512, 512, 512, 512, 512, 1399, 1398, 1383, 1367, 1382, 1396, 1351, -511, 1381, 1366, 1139, 1139, 1079, 1079, 1124, 1124, 1364, 1349, 1363, 1333, 882, 882,
        882, 882, 807, 807, 807, 807, 1094, 1094, 1136, 1136, 373, 341, 535, 535, 881, 775, 867, 822, 774, -591, 324, 338, -671, 849, 550, 550, 866, 864, 609, 609, 293, 336, 534, 534, 789,
        835, 773, -751, 834, 804, 308, 307, 833, 788, 832, 772, 562, 562, 547, 547, 305, 275, 560, 515, 290, 290, -252, -397, -477, -557, -622, -653, -719, -735, -750, 1329, 1299, 1314,
        1057, 1057, 1042, 1042, 1312, 1282, 1024, 1024, 785, 785, 785, 785, 784, 784, 784, 784, 769, 769, 769, 769, -383, 1127, 1141, 1111, 1126, 1140, 1095, 1110, 869, 869, 883, 883, 1079,
        1109, 882, 882, 375, 374, 807, 868, 838, 881, 791, -463, 867, 822, 368, 263, 852, 837, 836, -543, 610, 610, 550, 550, 352, 336, 534, 534, 865, 774, 851, 821, 850, 805, 593, 533,
        579, 564, 773, 832, 578, 578, 548, 548, 577, 577, 307, 276, 306, 291, 516, 560, 259, 259, -250, -2107, -2507, -2764, -2909, -2974, -3007, -3023, 1041, 1041, 1040, 1040, 769, 769,
        769, 769, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, -767, -1052, -1213, -1277, -1358, -1405, -1469, -1535, -1550, -1582, -1614, -1647, -1662,
        -1694, -1726, -1759, -1774, -1807, -1822, -1854, -1886, 1565, -1919, -1935, -1951, -1967, 1731, 1730, 1580, 1717, -1983, 1729, 1564, -1999, 1548, -2015, -2031, 1715, 1595, -2047,
        1714, -2063, 1610, -2079, 1609, -2095, 1323, 1323, 1457, 1457, 1307, 1307, 1712, 1547, 1641, 1700, 1699, 1594, 1685, 1625, 1442, 1442, 1322, 1322, -780, -973, -910, 1279, 1278,
        1277, 1262, 1276, 1261, 1275, 1215, 1260, 1229, -959, 974, 974, 989, 989, -943, 735, 478, 478, 495, 463, 506, 414, -1039, 1003, 958, 1017, 927, 942, 987, 957, 431, 476, 1272, 1167,
        1228, -1183, 1256, -1199, 895, 895, 941, 941, 1242, 1227, 1212, 1135, 1014, 1014, 490, 489, 503, 487, 910, 1013, 985, 925, 863, 894, 970, 955, 1012, 847, -1343, 831, 755, 755, 984,
        909, 428, 366, 754, 559, -1391, 752, 486, 457, 924, 997, 698, 698, 983, 893, 740, 740, 908, 877, 739, 739, 667, 667, 953, 938, 497, 287, 271, 271, 683, 606, 590, 712, 726, 574, 302,
        302, 738, 736, 481, 286, 526, 725, 605, 711, 636, 724, 696, 651, 589, 681, 666, 710, 364, 467, 573, 695, 466, 466, 301, 465, 379, 379, 709, 604, 665, 679, 316, 316, 634, 633, 436,
        436, 464, 269, 424, 394, 452, 332, 438, 363, 347, 408, 393, 448, 331, 422, 362, 407, 392, 421, 346, 406, 391, 376, 375, 359, 1441, 1306, -2367, 1290, -2383, 1337, -2399, -2415,
        1426, 1321, -2431, 1411, 1336, -2447, -2463, -2479, 1169, 1169, 1049, 1049, 1424, 1289, 1412, 1352, 1319, -2495, 1154, 1154, 1064, 1064, 1153, 1153, 416, 390, 360, 404, 403, 389,
        344, 374, 373, 343, 358, 372, 327, 357, 342, 311, 356, 326, 1395, 1394, 1137, 1137, 1047, 1047, 1365, 1392, 1287, 1379, 1334, 1364, 1349, 1378, 1318, 1363, 792, 792, 792, 792, 1152,
        1152, 1032, 1032, 1121, 1121, 1046, 1046, 1120, 1120, 1030, 1030, -2895, 1106, 1061, 1104, 849, 849, 789, 789, 1091, 1076, 1029, 1090, 1060, 1075, 833, 833, 309, 324, 532, 532, 832,
        772, 818, 803, 561, 561, 531, 560, 515, 546, 289, 274, 288, 258, -250, -1179, -1579, -1836, -1996, -2124, -2253, -2333, -2413, -2477, -2542, -2574, -2607, -2622, -2655, 1314, 1313,
        1298, 1312, 1282, 785, 785, 785, 785, 1040, 1040, 1025, 1025, 768, 768, 768, 768, -766, -798, -830, -862, -895, -911, -927, -943, -959, -975, -991, -1007, -1023, -1039, -1055,
        -1070, 1724, 1647, -1103, -1119, 1631, 1767, 1662, 1738, 1708, 1723, -1135, 1780, 1615, 1779, 1599, 1677, 1646, 1778, 1583, -1151, 1777, 1567, 1737, 1692, 1765, 1722, 1707, 1630,
        1751, 1661, 1764, 1614, 1736, 1676, 1763, 1750, 1645, 1598, 1721, 1691, 1762, 1706, 1582, 1761, 1566, -1167, 1749, 1629, 767, 766, 751, 765, 494, 494, 735, 764, 719, 749, 734, 763,
        447, 447, 748, 718, 477, 506, 431, 491, 446, 476, 461, 505, 415, 430, 475, 445, 504, 399, 460, 489, 414, 503, 383, 474, 429, 459, 502, 502, 746, 752, 488, 398, 501, 473, 413, 472,
        486, 271, 480, 270, -1439, -1455, 1357, -1471, -1487, -1503, 1341, 1325, -1519, 1489, 1463, 1403, 1309, -1535, 1372, 1448, 1418, 1476, 1356, 1462, 1387, -1551, 1475, 1340, 1447,
        1402, 1386, -1567, 1068, 1068, 1474, 1461, 455, 380, 468, 440, 395, 425, 410, 454, 364, 467, 466, 464, 453, 269, 409, 448, 268, 432, 1371, 1473, 1432, 1417, 1308, 1460, 1355, 1446,
        1459, 1431, 1083, 1083, 1401, 1416, 1458, 1445, 1067, 1067, 1370, 1457, 1051, 1051, 1291, 1430, 1385, 1444, 1354, 1415, 1400, 1443, 1082, 1082, 1173, 1113, 1186, 1066, 1185, 1050,
        -1967, 1158, 1128, 1172, 1097, 1171, 1081, -1983, 1157, 1112, 416, 266, 375, 400, 1170, 1142, 1127, 1065, 793, 793, 1169, 1033, 1156, 1096, 1141, 1111, 1155, 1080, 1126, 1140, 898,
        898, 808, 808, 897, 897, 792, 792, 1095, 1152, 1032, 1125, 1110, 1139, 1079, 1124, 882, 807, 838, 881, 853, 791, -2319, 867, 368, 263, 822, 852, 837, 866, 806, 865, -2399, 851, 352,
        262, 534, 534, 821, 836, 594, 594, 549, 549, 593, 593, 533, 533, 848, 773, 579, 579, 564, 578, 548, 563, 276, 276, 577, 576, 306, 291, 516, 560, 305, 305, 275, 259, -251, -892,
        -2058, -2620, -2828, -2957, -3023, -3039, 1041, 1041, 1040, 1040, 769, 769, 769, 769, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, -511, -527,
        -543, -559, 1530, -575, -591, 1528, 1527, 1407, 1526, 1391, 1023, 1023, 1023, 1023, 1525, 1375, 1268, 1268, 1103, 1103, 1087, 1087, 1039, 1039, 1523, -604, 815, 815, 815, 815, 510,
        495, 509, 479, 508, 463, 507, 447, 431, 505, 415, 399, -734, -782, 1262, -815, 1259, 1244, -831, 1258, 1228, -847, -863, 1196, -879, 1253, 987, 987, 748, -767, 493, 493, 462, 477,
        414, 414, 686, 669, 478, 446, 461, 445, 474, 429, 487, 458, 412, 471, 1266, 1264, 1009, 1009, 799, 799, -1019, -1276, -1452, -1581, -1677, -1757, -1821, -1886, -1933, -1997, 1257,
        1257, 1483, 1468, 1512, 1422, 1497, 1406, 1467, 1496, 1421, 1510, 1134, 1134, 1225, 1225, 1466, 1451, 1374, 1405, 1252, 1252, 1358, 1480, 1164, 1164, 1251, 1251, 1238, 1238, 1389,
        1465, -1407, 1054, 1101, -1423, 1207, -1439, 830, 830, 1248, 1038, 1237, 1117, 1223, 1148, 1236, 1208, 411, 426, 395, 410, 379, 269, 1193, 1222, 1132, 1235, 1221, 1116, 976, 976,
        1192, 1162, 1177, 1220, 1131, 1191, 963, 963, -1647, 961, 780, -1663, 558, 558, 994, 993, 437, 408, 393, 407, 829, 978, 813, 797, 947, -1743, 721, 721, 377, 392, 844, 950, 828, 890,
        706, 706, 812, 859, 796, 960, 948, 843, 934, 874, 571, 571, -1919, 690, 555, 689, 421, 346, 539, 539, 944, 779, 918, 873, 932, 842, 903, 888, 570, 570, 931, 917, 674, 674, -2575,
        1562, -2591, 1609, -2607, 1654, 1322, 1322, 1441, 1441, 1696, 1546, 1683, 1593, 1669, 1624, 1426, 1426, 1321, 1321, 1639, 1680, 1425, 1425, 1305, 1305, 1545, 1668, 1608, 1623, 1667,
        1592, 1638, 1666, 1320, 1320, 1652, 1607, 1409, 1409, 1304, 1304, 1288, 1288, 1664, 1637, 1395, 1395, 1335, 1335, 1622, 1636, 1394, 1394, 1319, 1319, 1606, 1621, 1392, 1392, 1137,
        1137, 1137, 1137, 345, 390, 360, 375, 404, 373, 1047, -2751, -2767, -2783, 1062, 1121, 1046, -2799, 1077, -2815, 1106, 1061, 789, 789, 1105, 1104, 263, 355, 310, 340, 325, 354, 352,
        262, 339, 324, 1091, 1076, 1029, 1090, 1060, 1075, 833, 833, 788, 788, 1088, 1028, 818, 818, 803, 803, 561, 561, 531, 531, 816, 771, 546, 546, 289, 274, 288, 258, -253, -317, -381,
        -446, -478, -509, 1279, 1279, -811, -1179, -1451, -1756, -1900, -2028, -2189, -2253, -2333, -2414, -2445, -2511, -2526, 1313, 1298, -2559, 1041, 1041, 1040, 1040, 1025, 1025, 1024,
        1024, 1022, 1007, 1021, 991, 1020, 975, 1019, 959, 687, 687, 1018, 1017, 671, 671, 655, 655, 1016, 1015, 639, 639, 758, 758, 623, 623, 757, 607, 756, 591, 755, 575, 754, 559, 543,
        543, 1009, 783, -575, -621, -685, -749, 496, -590, 750, 749, 734, 748, 974, 989, 1003, 958, 988, 973, 1002, 942, 987, 957, 972, 1001, 926, 986, 941, 971, 956, 1000, 910, 985, 925,
        999, 894, 970, -1071, -1087, -1102, 1390, -1135, 1436, 1509, 1451, 1374, -1151, 1405, 1358, 1480, 1420, -1167, 1507, 1494, 1389, 1342, 1465, 1435, 1450, 1326, 1505, 1310, 1493,
        1373, 1479, 1404, 1492, 1464, 1419, 428, 443, 472, 397, 736, 526, 464, 464, 486, 457, 442, 471, 484, 482, 1357, 1449, 1434, 1478, 1388, 1491, 1341, 1490, 1325, 1489, 1463, 1403,
        1309, 1477, 1372, 1448, 1418, 1433, 1476, 1356, 1462, 1387, -1439, 1475, 1340, 1447, 1402, 1474, 1324, 1461, 1371, 1473, 269, 448, 1432, 1417, 1308, 1460, -1711, 1459, -1727, 1441,
        1099, 1099, 1446, 1386, 1431, 1401, -1743, 1289, 1083, 1083, 1160, 1160, 1458, 1445, 1067, 1067, 1370, 1457, 1307, 1430, 1129, 1129, 1098, 1098, 268, 432, 267, 416, 266, 400, -1887,
        1144, 1187, 1082, 1173, 1113, 1186, 1066, 1050, 1158, 1128, 1143, 1172, 1097, 1171, 1081, 420, 391, 1157, 1112, 1170, 1142, 1127, 1065, 1169, 1049, 1156, 1096, 1141, 1111, 1155,
        1080, 1126, 1154, 1064, 1153, 1140, 1095, 1048, -2159, 1125, 1110, 1137, -2175, 823, 823, 1139, 1138, 807, 807, 384, 264, 368, 263, 868, 838, 853, 791, 867, 822, 852, 837, 866, 806,
        865, 790, -2319, 851, 821, 836, 352, 262, 850, 805, 849, -2399, 533, 533, 835, 820, 336, 261, 578, 548, 563, 577, 532, 532, 832, 772, 562, 562, 547, 547, 305, 275, 560, 515, 290,
        290, 288, 258
    ];
    /// <summary>Start of each of the 32 code tables in <see cref="PairCodes"/>.</summary>
    internal static readonly short[] PairStarts = [0, 32, 64, 98, 0, 132, 180, 218, 292, 364, 426, 538, 648, 746, 0, 1126, 1460, 1460, 1460, 1460, 1460, 1460, 1460, 1460, 1842, 1842, 1842, 1842, 1842, 1842, 1842, 1842];

    /// <summary>Extra bits for values of 15 and more, for each code table.</summary>
    static ReadOnlySpan<byte> ExtraBits => [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 10, 13, 4, 5, 6, 7, 8, 9, 11, 13];

    // Codes for four values that are at most 1.
    static ReadOnlySpan<byte> FourCodes => [130, 162, 193, 209, 44, 28, 76, 140, 9, 9, 9, 9, 9, 9, 9, 9, 190, 254, 222, 238, 126, 94, 157, 157, 109, 61, 173, 205];
    static ReadOnlySpan<byte> PlainFourCodes => [252, 236, 220, 204, 188, 172, 156, 140, 124, 108, 92, 76, 60, 44, 28, 12];

    /// <summary>How many scale factors share a number of bits, for long, mixed and short blocks. The first four are for MPEG 1.</summary>
    static readonly byte[][] FactorGroups = [
        [6, 5, 5, 5, 6, 5, 5, 5, 6, 5, 7, 3, 11, 10, 0, 0, 7, 7, 7, 0, 6, 6, 6, 3, 8, 8, 5, 0],
        [8, 9, 6, 12, 6, 9, 9, 9, 6, 9, 12, 6, 15, 18, 0, 0, 6, 15, 12, 0, 6, 12, 9, 6, 6, 18, 9, 0],
        [9, 9, 6, 12, 9, 9, 9, 9, 9, 9, 12, 6, 18, 18, 0, 0, 12, 12, 12, 0, 12, 9, 9, 6, 15, 12, 9, 0]
    ];
    static ReadOnlySpan<byte> FactorBits => [0, 1, 2, 3, 12, 5, 6, 7, 9, 10, 11, 13, 14, 15, 18, 19];
    static ReadOnlySpan<byte> FactorBases => [5, 5, 4, 4, 5, 5, 4, 1, 4, 3, 1, 1, 5, 6, 6, 1, 4, 4, 4, 1, 4, 3, 1, 1];
    static ReadOnlySpan<byte> HighPitchBoost => [1, 1, 1, 1, 2, 2, 3, 3, 3, 2];

    /// <summary>Thousands of bits per second for MPEG 2 and 1, each for Layer III, II and I.</summary>
    static readonly int[][] BitRates = [
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160], [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160], [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
        [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320], [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384], [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448]
    ];

    static ReadOnlySpan<float> AliasOwn => [0.85749293f, 0.88174200f, 0.94962865f, 0.98331459f, 0.99551782f, 0.99916056f, 0.99989920f, 0.99999316f];
    static ReadOnlySpan<float> AliasOther => [0.51449576f, 0.47173197f, 0.31337745f, 0.18191320f, 0.09457419f, 0.04096558f, 0.01419856f, 0.00369997f];
    static ReadOnlySpan<float> Turns9 => [0.73727734f, 0.79335334f, 0.84339145f, 0.88701083f, 0.92387953f, 0.95371695f, 0.97629601f, 0.99144486f, 0.99904822f, 0.67559021f, 0.60876143f, 0.53729961f, 0.46174861f, 0.38268343f, 0.30070580f, 0.21643961f, 0.13052619f, 0.04361938f];
    static ReadOnlySpan<float> Turns3 => [0.79335334f, 0.92387953f, 0.99144486f, 0.60876143f, 0.38268343f, 0.13052619f];
    static ReadOnlySpan<float> LongWindow => [0.99904822f, 0.99144486f, 0.97629601f, 0.95371695f, 0.92387953f, 0.88701083f, 0.84339145f, 0.79335334f, 0.73727734f, 0.04361938f, 0.13052619f, 0.21643961f, 0.30070580f, 0.38268343f, 0.46174861f, 0.53729961f, 0.60876143f, 0.67559021f];
    static ReadOnlySpan<float> StopWindow => [1, 1, 1, 1, 1, 1, 0.99144486f, 0.92387953f, 0.79335334f, 0, 0, 0, 0, 0, 0, 0.13052619f, 0.38268343f, 0.60876143f];
    static ReadOnlySpan<float> CosineFactors => [
        10.19000816f, 0.50060302f, 0.50241929f, 3.40760851f, 0.50547093f, 0.52249861f, 2.05778098f, 0.51544732f, 0.56694406f, 1.48416460f, 0.53104258f, 0.64682180f,
        1.16943991f, 0.55310392f, 0.78815460f, 0.97256821f, 0.58293498f, 1.06067765f, 0.83934963f, 0.62250412f, 1.72244716f, 0.74453628f, 0.67480832f, 5.10114861f
    ];

    /// <summary>Loudness on the left side for each direction in MPEG 1. The right side gets the rest.</summary>
    static ReadOnlySpan<float> LeftShares => [0, 0.21132487f, 0.36602540f, 0.5f, 0.63397460f, 0.78867513f, 1];

    /// <summary>The values are stored as their power of 3/4.</summary>
    static readonly float[] Powers = [.. Enumerable.Range(0, 15 + (1 << 13)).Select(value => (float) Math.Pow(value, 4 / 3.0))];

    // What stays from one frame to the next
    private readonly byte[] reservoir = new byte[LargestReservoir];
    private readonly float[][] overlaps = [new float[BandCount * 9], new float[BandCount * 9]];
    private readonly float[] filterMemory = new float[FilterMemory];
    private int reservoirLength;

    // Work space of one frame. The zeros after the longest data let the reader look ahead.
    private readonly byte[] data = new byte[LargestReservoir + LargestFreeFrame + 256];
    private readonly float[] lines = new float[2 * GranuleSize], factors = new float[40], filter = new float[(LinesPerBand + 15) * 64], ordered = new float[GranuleSize];
    private readonly byte[][] directions = [new byte[40], new byte[40]];
    private readonly Part[] parts = [new(), new(), new(), new()];

    /// <summary>One channel of one granule, which is half a frame in MPEG 1 and a whole one in MPEG 2.</summary>
    sealed class Part {
        public byte[] Bands = [];
        public int Length, PairCount, Gain, FactorCode, BlockKind, LongCount, ShortCount, FactorStep, SharedFactors;
        public bool IsMixed, HasBoost, HasPlainFours;
        public readonly int[] Tables = new int[3], RegionSizes = new int[3], BlockGains = new int[3];
    }

    /// <summary>Checks if the file starts with a tag that is usual for MP3, or if several frames follow each other near its start.</summary>
    public static bool IsMp3(ReadOnlySpan<byte> file) {
        int start = AudioTags.Length(file), freeSize = 0;
        file = file[..^AudioTags.EndLength(file)];
        return start > 0 || FindFrame(file, 0, Math.Min(file.Length, SearchLength), ref freeSize) >= 0;
    }

    /// <summary>Unpacks a whole file. Junk between frames is skipped, and frames whose data is missing become silence.</summary>
    /// <param name="file">File contents.</param>
    /// <returns>One array per channel with values from -1 to 1, and the samples per second.</returns>
    public static (float[][] Channels, int SampleRate) Decode(ReadOnlySpan<byte> file) {
        file = file[..^AudioTags.EndLength(file)];
        int freeSize = 0, position = FindFrame(file, AudioTags.Length(file), file.Length, ref freeSize);
        if (position < 0) {
            throw new InvalidDataException(Damaged);
        }
        Header first = new(file[position..]);
        if (!first.IsLayer3) {
            throw new NotSupportedException("This is MPEG sound of Layer I or II. Only Layer III, which is MP3, can be read.");
        }
        int channelCount = first.ChannelCount, frameSize = first.Size(freeSize), delay = 0, padding = 0, count = 0;
        if (ReadInfo(file.Slice(position, frameSize), first) is (int Frames, int Delay, int Padding) info) {
            position += frameSize;                              // this frame only describes the others
            (delay, padding) = (info.Delay, info.Padding);
            channelCount = position < file.Length - HeaderSize && first.Fits(file[position..]) ? new Header(file[position..]).ChannelCount : channelCount;
        } else {
            info = default;
        }

        Mp3Decoder decoder = new();
        float[][] channels = [.. Enumerable.Range(0, channelCount).Select(_ => new float[1 << 16])];
        int frames = 0;
        while (position < file.Length) {
            bool follows = position + HeaderSize <= file.Length && first.Fits(file[position..]);
            int size = follows ? new Header(file[position..]).Size(freeSize) : 0, next = position + size;
            if (!follows || next + HeaderSize <= file.Length && !first.Fits(file[next..])) {
                int found = FindFrame(file, follows ? position + 1 : position, file.Length, ref freeSize);
                if (found < 0 && !follows) {
                    break;
                }
                if (found >= 0 && (!follows || found < next)) {     // otherwise the frame is fine, and something else comes after it
                    decoder.reservoirLength = 0;
                    position = found;
                    size = new Header(file[position..]).Size(freeSize);
                }
            }
            if (position + size > file.Length) {
                break;                                          // the last frame was cut off
            }
            Header header = new(file[position..]);
            if (header.SampleRate != first.SampleRate || header.ChannelCount != channelCount || !header.IsLayer3) {
                throw new NotSupportedException("The MP3 file changes its channels, sample rate or layer on the way. That is not supported.");
            }
            if (count + header.SampleCount > channels[0].Length) {
                for (int channel = 0; channel < channelCount; channel++) {
                    Array.Resize(ref channels[channel], checked(2 * channels[channel].Length));
                }
            }
            decoder.DecodeFrame(file.Slice(position + HeaderSize, size - HeaderSize), header, channels, count);
            count += header.SampleCount;
            position += size;
            frames++;
        }
        if (frames is 0) {
            throw new InvalidDataException(Damaged);
        }
        // The encoder adds silence at both ends and says how much. If the end is missing, so is its silence.
        int start = Math.Min(delay, count), end = Math.Max(start, frames >= info.Frames ? count - padding : count);
        return ([.. channels.Select(channel => channel[start..end])], first.SampleRate);
    }

    /// <summary>The four bytes in front of each frame.</summary>
    readonly struct Header(ReadOnlySpan<byte> bytes) {
        private readonly byte kind = bytes[1], rates = bytes[2], mode = bytes[3];

        public bool IsMpeg1 => (kind & 8) is not 0;
        public bool IsLayer3 => (kind & 6) is 2;
        public bool HasChecksum => (kind & 1) is 0;
        public int ChannelCount => mode >= 0xC0 ? 1 : 2;
        public bool IsJoint => (mode & 0xC0) is 0x40;
        public bool HasMidSide => IsJoint && (mode & 0x20) is not 0;
        public bool HasDirections => IsJoint && (mode & 0x10) is not 0;
        public int SampleCount => (kind & 6) is 6 ? 384 : (kind & 14) is 2 ? 576 : 1152;
        public int SampleRate => ((rates >> 2 & 3) switch { 0 => 44100, 1 => 48000, _ => 32000 }) >> (IsMpeg1 ? 0 : (kind & 16) is not 0 ? 1 : 2);

        /// <summary>Row in the tables of bands. The two lowest rates of MPEG 2.5 share the first row.</summary>
        public int RateIndex => Math.Max(0, (rates >> 2 & 3) + ((kind >> 3 & 1) + (kind >> 4 & 1)) * 3 - 1);

        /// <summary>8000 samples per second have wider bands than all others.</summary>
        public bool IsSlowest => !IsMpeg1 && (kind & 16) is 0 && (rates >> 2 & 3) is 2;

        /// <summary>Bytes of the whole frame. Frames without a bit rate all have the same size, apart from a byte that evens out the rate.</summary>
        public int Size(int freeSize) {
            int slot = (kind & 6) is 6 ? 4 : 1, size = SampleCount * BitRates[(IsMpeg1 ? 3 : 0) + (kind >> 1 & 3) - 1][rates >> 4] * 125 / SampleRate;
            return (size is 0 ? freeSize : size / slot * slot) + Padding;
        }

        public int Padding => (rates & 2) is 0 ? 0 : (kind & 6) is 6 ? 4 : 1;
        public bool IsFree => rates < 16;

        /// <summary>Checks if another frame of the same kind starts here.</summary>
        public bool Fits(ReadOnlySpan<byte> other) => IsValid(other) && ((kind ^ other[1]) & 0xFE) is 0 && ((rates ^ other[2]) & 0x0C) is 0 && IsFree == other[2] < 16;

        public static bool IsValid(ReadOnlySpan<byte> bytes)
            => bytes.Length >= HeaderSize && bytes[0] is 0xFF && ((bytes[1] & 0xF0) is 0xF0 || (bytes[1] & 0xFE) is 0xE2) && (bytes[1] & 6) is not 0 && bytes[2] < 0xF0 && (bytes[2] & 12) is not 12;
    }

    /// <summary>Finds the next frame that others of the same kind follow. Two bytes that look like a start are common, a row of them is not.</summary>
    /// <returns>Its position, or -1.</returns>
    static int FindFrame(ReadOnlySpan<byte> file, int from, int to, ref int freeSize) {
        int tries = 0;
        for (int position = from; position < to; position++) {
            int skipped = file[position..to].IndexOf((byte) 0xFF);
            if (skipped < 0) {
                return -1;
            }
            position += skipped;
            if (!Header.IsValid(file[position..])) {
                continue;
            }
            Header header = new(file[position..]);
            int free = header.IsFree && tries++ < FreeTries ? FreeSize(file[position..], header) : 0;             // rare in real files, and slow to look for
            if (header.IsFree && free is 0) {
                continue;
            }
            int next = position, matches = 0;
            bool isRow = true;
            while (matches < FramesToCheck) {
                next += new Header(file[next..]).Size(free);
                if (next + HeaderSize > file.Length) {
                    isRow = matches > 0 || position == from && next == file.Length;         // a single frame must fill the file
                    break;
                }
                if (!header.Fits(file[next..])) {
                    isRow = matches > 0 && file.Slice(next, HeaderSize).IndexOfAnyExcept((byte) 0) < 0;
                    break;
                }
                matches++;
            }
            if (isRow) {
                freeSize = free;
                return position;
            }
        }
        return -1;
    }

    /// <summary>Size of frames without a bit rate, without the extra byte: the distance to the next one, if a third follows at the same distance.</summary>
    static int FreeSize(ReadOnlySpan<byte> file, Header header) {
        for (int distance = HeaderSize + SideLength(header); distance < LargestFreeFrame && distance + HeaderSize <= file.Length; distance++) {
            if (header.Fits(file[distance..])) {
                int size = distance - header.Padding, third = distance + size + new Header(file[distance..]).Padding;
                if (third + HeaderSize <= file.Length && header.Fits(file[third..])) {
                    return size;
                }
            }
        }
        return 0;
    }

    /// <summary>Reads the first frame if it holds no sound but tells about the file, as encoders write it.</summary>
    /// <returns>Number of frames, and the samples that the encoder added at the start and the end.</returns>
    static (int Frames, int Delay, int Padding)? ReadInfo(ReadOnlySpan<byte> frame, Header header) {
        int position = HeaderSize + SideLength(header);
        if (frame.Length >= HeaderSize + 32 + 4 && frame[(HeaderSize + 32)..].StartsWith("VBRI"u8)) {
            return (0, 0, 0);
        }
        bool IsInfo(ReadOnlySpan<byte> bytes) => bytes.StartsWith("Xing"u8) || bytes.StartsWith("Info"u8);
        if (position + 8 > frame.Length || !IsInfo(frame[position..])) {
            position += 2;                                      // some programs count the checksum, others do not
            if (!header.HasChecksum || position + 8 > frame.Length || !IsInfo(frame[position..])) {
                return null;
            }
        }
        int flags = frame[position + 7], frames = 0;
        position += 8;
        if ((flags & 1) is not 0 && position + 4 <= frame.Length) {
            frames = BinaryPrimitives.ReadInt32BigEndian(frame[position..]);
        }
        position += ((flags & 1) is not 0 ? 4 : 0) + ((flags & 2) is not 0 ? 4 : 0) + ((flags & 4) is not 0 ? 100 : 0) + ((flags & 8) is not 0 ? 4 : 0);
        if (position + 24 > frame.Length || frame[position] is 0) {
            return (frames, 0, 0);
        }
        int packed = frame[position + 21] << 16 | frame[position + 22] << 8 | frame[position + 23], before = packed >> 12, after = packed & 0xFFF;
        return packed is 0 ? (frames, 0, 0) : (frames, before + DecoderDelay, Math.Max(0, after - DecoderDelay));
    }

    static int SideLength(Header header) => header.IsMpeg1 ? header.ChannelCount is 1 ? 17 : 32 : header.ChannelCount is 1 ? 9 : 17;

    /// <summary>Unpacks one frame. If its data is damaged or lies in a missing frame, the sound fades out.</summary>
    private void DecodeFrame(ReadOnlySpan<byte> frame, Header header, float[][] channels, int start) {
        int granules = header.IsMpeg1 ? 2 : 1, sideStart = header.HasChecksum ? 2 : 0, dataStart = sideStart + SideLength(header);
        int back = dataStart <= frame.Length ? ReadSide(frame[sideStart..dataStart], header, 8 * (frame.Length - dataStart)) : -1, have = Math.Min(Math.Max(back, 0), reservoirLength), length = 0;
        bool isComplete = back >= 0 && reservoirLength >= back;
        if (back >= 0) {
            length = have + frame.Length - dataStart;
            Array.Clear(data);
            reservoir.AsSpan(reservoirLength - have, have).CopyTo(data);
            frame[dataStart..].CopyTo(data.AsSpan(have));
        }
        Bits bits = new(data);
        for (int granule = 0; granule < granules; granule++) {
            Array.Clear(lines);
            for (int channel = 0; isComplete && channel < header.ChannelCount; channel++) {
                Part part = parts[granule * header.ChannelCount + channel];
                int end = bits.Position + part.Length;
                ReadFactors(ref bits, part, header, channel);
                ReadLines(ref bits, part, lines.AsSpan(channel * GranuleSize, GranuleSize), end);
                bits.Position = end;
            }
            if (isComplete && header.HasDirections) {
                SpreadDirections(parts[2 * granule], parts[2 * granule + 1], header);
            } else if (isComplete && header.HasMidSide) {
                SplitMidSide(0, GranuleSize);
            }
            for (int channel = 0; channel < header.ChannelCount; channel++) {
                ToBands(lines.AsSpan(channel * GranuleSize, GranuleSize), overlaps[channel], isComplete ? parts[granule * header.ChannelCount + channel] : null, header.IsSlowest);
            }
            ToSamples(channels, start + granule * GranuleSize);
        }
        // What is left belongs to the next frames. After damage, only this frame can be trusted.
        int used = isComplete ? Math.Min((bits.Position + 7) / 8, length) : 0, left = Math.Min(length - used, LargestReservoir);
        data.AsSpan(length - left, left).CopyTo(reservoir);
        reservoirLength = left;
    }

    /// <summary>Reads how the data of the frame is packed.</summary>
    /// <returns>How many bytes before this frame its data starts, or -1 if the values make no sense.</returns>
    private int ReadSide(ReadOnlySpan<byte> side, Header header, int frameBits) {
        Span<byte> padded = stackalloc byte[48];
        side.CopyTo(padded);
        Bits bits = new(padded);
        int channelCount = header.ChannelCount, partCount = header.IsMpeg1 ? 2 * channelCount : channelCount, back, shared = 0, total = 0;
        if (header.IsMpeg1) {
            back = bits.Read(9);
            bits.Read(channelCount is 1 ? 5 : 3);               // free for the encoder
            shared = bits.Read(4 * channelCount);
        } else {
            back = bits.Read(8);
            bits.Read(channelCount);
        }
        for (int index = 0; index < partCount; index++) {
            Part part = parts[index];
            part.SharedFactors = header.IsMpeg1 && index >= channelCount ? shared >> 4 * (partCount - 1 - index) & 15 : 0;      // only the second half can use those of the first
            part.Length = bits.Read(12);
            total += part.Length;
            part.PairCount = bits.Read(9);
            part.Gain = bits.Read(8);
            part.FactorCode = bits.Read(header.IsMpeg1 ? 4 : 9);
            part.Bands = LongBands[header.RateIndex];
            (part.LongCount, part.ShortCount, part.BlockKind, part.IsMixed) = (22, 0, 0, false);
            if (part.PairCount > GranuleSize / 2) {
                return -1;
            }
            if (bits.Read(1) is 1) {
                part.BlockKind = bits.Read(2);
                part.IsMixed = bits.Read(1) is 1;
                if (part.BlockKind is 0) {
                    return -1;
                }
                (part.RegionSizes[0], part.RegionSizes[1]) = (7, 255);
                if (part.BlockKind is ShortBlock) {
                    part.SharedFactors = 0;
                    if (part.IsMixed) {
                        part.Bands = MixedBands[header.RateIndex];
                        (part.LongCount, part.ShortCount) = (header.IsMpeg1 ? 8 : 6, 30);
                    } else {
                        part.Bands = ShortBands[header.RateIndex];
                        (part.LongCount, part.ShortCount, part.RegionSizes[0]) = (0, 39, 8);
                    }
                }
                (part.Tables[0], part.Tables[1], part.Tables[2]) = (bits.Read(5), bits.Read(5), 0);
                for (int block = 0; block < 3; block++) {
                    part.BlockGains[block] = bits.Read(3);
                }
            } else {
                for (int region = 0; region < 3; region++) {
                    part.Tables[region] = bits.Read(5);
                }
                (part.RegionSizes[0], part.RegionSizes[1], part.RegionSizes[2]) = (bits.Read(4), bits.Read(3), 255);
            }
            part.HasBoost = header.IsMpeg1 ? bits.Read(1) is 1 : part.FactorCode >= 500;
            part.FactorStep = bits.Read(1) + 1;
            part.HasPlainFours = bits.Read(1) is 1;
        }
        return total <= frameBits + 8 * back ? back : -1;
    }

    /// <summary>Reads how loud each band is. In the right channel, these numbers can stand for directions instead.</summary>
    private void ReadFactors(ref Bits bits, Part part, Header header, int channel) {
        Span<byte> widths = stackalloc byte[4];
        Span<int> steps = stackalloc int[40];
        steps.Clear();
        ReadOnlySpan<byte> groups = FactorGroups[part.ShortCount is 0 ? 0 : part.LongCount > 0 ? 1 : 2];
        Span<byte> stored = directions[channel];
        if (header.IsMpeg1) {
            int packed = FactorBits[part.FactorCode];
            widths[0] = widths[1] = (byte) (packed >> 2);
            widths[2] = widths[3] = (byte) (packed & 3);
        } else {
            int isDirection = header.HasDirections && channel is 1 ? 1 : 0, code = part.FactorCode >> isDirection, row = 12 * isDirection;
            while (code >= 0) {
                int product = 1;
                for (int i = 3; i >= 0; i--) {
                    widths[i] = (byte) (code / product % FactorBases[row + i]);
                    product *= FactorBases[row + i];
                }
                code -= product;
                row += 4;
            }
            groups = groups[row..];
        }
        int band = 0;
        for (int group = 0; group < 4 && groups[group] is not 0; group++) {
            int width = widths[group], none = header.IsMpeg1 ? -1 : (1 << width) - 1;
            for (int end = band + groups[group]; band < end; band++) {
                if ((part.SharedFactors & 8 >> group) is 0) {
                    int value = bits.Read(width);
                    stored[band] = (byte) (width > 0 && value == none ? 255 : value);       // 255 means that the band has no direction
                    steps[band] = value;
                } else {
                    steps[band] = stored[band];
                }
            }
        }
        if (part.ShortCount > 0) {
            for (int i = 0; i < part.ShortCount; i++) {
                steps[part.LongCount + i] += part.BlockGains[i % 3] << (3 - part.FactorStep);
            }
        } else if (part.HasBoost) {
            for (int i = 0; i < HighPitchBoost.Length; i++) {
                steps[11 + i] += HighPitchBoost[i];
            }
        }
        int gain = part.Gain - 214 - (header.HasMidSide ? 2 : 0);
        for (int i = 0; i < part.LongCount + part.ShortCount; i++) {
            factors[i] = (float) Math.Pow(2, (gain - (steps[i] << part.FactorStep)) / 4.0);
        }
    }

    /// <summary>Reads the strength of all pitches: pairs of any size first, then groups of four that are at most 1, then nothing.</summary>
    private void ReadLines(ref Bits bits, Part part, Span<float> target, int end) {
        ReadOnlySpan<byte> bands = part.Bands;
        int line = 0, band = 0, pairs = part.PairCount, bandEnd = 0;
        for (int region = 0; pairs > 0 && bits.Position <= end; region++) {
            int table = part.Tables[region], extra = ExtraBits[table], start = PairStarts[table];
            for (int left = part.RegionSizes[region]; pairs > 0 && left >= 0; left--) {
                float factor = factors[band];
                bandEnd += bands[band++];
                for (; line < bandEnd && pairs > 0; line += 2, pairs--) {
                    if (bits.Position > end) {
                        return;
                    }
                    ulong ahead = bits.Ahead;                   // 57 bits, and a pair needs at most 47
                    int width = 5, used = 0, leaf = PairCodes[start + (int) (ahead >> 59)];
                    while (leaf < 0) {
                        ahead <<= width;
                        used += width;
                        width = leaf & 7;
                        leaf = PairCodes[start + (int) (ahead >> (64 - width)) - (leaf >> 3)];
                    }
                    ahead <<= leaf >> 8;
                    used += leaf >> 8;
                    for (int i = 0; i < 2; i++, leaf >>= 4) {
                        int value = leaf & 15;
                        if (value is 0) {
                            continue;
                        }
                        if (value is 15 && extra > 0) {
                            value += (int) (ahead >> (64 - extra));
                            ahead <<= extra;
                            used += extra;
                        }
                        target[line + i] = (long) ahead < 0 ? -factor * Powers[value] : factor * Powers[value];
                        ahead <<= 1;
                        used++;
                    }
                    bits.Position += used;
                }
            }
        }
        ReadOnlySpan<byte> codes = part.HasPlainFours ? PlainFourCodes : FourCodes;
        while (line < GranuleSize) {
            ulong ahead = bits.Ahead;
            int leaf = codes[(int) (ahead >> 60)], used = leaf & 7;
            if ((leaf & 8) is 0) {
                leaf = codes[(leaf >> 3) + (int) (ahead << 4 >> (64 - (leaf & 3)))];
                used = leaf & 7;
            }
            if (bits.Position + used > end) {
                return;
            }
            ahead <<= used;
            for (int i = 0; i < 4 && line < GranuleSize; i++, line++) {
                while (line >= bandEnd) {
                    bandEnd += bands[band++];
                }
                if ((leaf & 128 >> i) is not 0) {
                    target[line] = (long) ahead < 0 ? -factors[band - 1] : factors[band - 1];
                    ahead <<= 1;
                    used++;
                }
            }
            bits.Position += used;
        }
    }

    /// <summary>Two channels can be stored as their mean and their difference.</summary>
    private void SplitMidSide(int from, int count) {
        for (int i = from; i < from + count; i++) {
            float middle = lines[i], side = lines[GranuleSize + i];
            (lines[i], lines[GranuleSize + i]) = (middle + side, middle - side);
        }
    }

    /// <summary>High pitches can be stored once for both channels, with a direction for each band. This starts above the last band that the right channel has itself.</summary>
    private void SpreadDirections(Part left, Part right, Header header) {
        ReadOnlySpan<byte> bands = left.Bands;
        Span<byte> places = directions[1];
        Span<int> last = [-1, -1, -1];
        int count = left.LongCount + left.ShortCount, blocks = left.ShortCount > 0 ? 3 : 1;
        for (int band = 0, line = GranuleSize; band < count; line += bands[band++]) {
            if (lines.AsSpan(line, bands[band]).IndexOfAnyExcept(0f) >= 0) {
                last[band % 3] = band;
            }
        }
        if (left.LongCount > 0) {
            last.Fill(Math.Max(Math.Max(last[0], last[1]), last[2]));
        }
        for (int block = 0; block < blocks; block++) {
            int top = count - blocks + block, below = top - blocks;                 // the highest band has no number of its own
            places[top] = last[block] >= below ? (byte) (header.IsMpeg1 ? 3 : 0) : places[below];
        }
        float louder = header.HasMidSide ? 1.41421356f : 1;
        for (int band = 0, line = 0; band < count; line += bands[band++]) {
            int place = places[band];
            if (band > last[band % 3] && place < (header.IsMpeg1 ? 7 : 64)) {
                float toLeft, toRight;
                if (header.IsMpeg1) {
                    toLeft = LeftShares[place];
                    toRight = 1 - toLeft;
                } else {
                    float quieter = (float) Math.Pow(2, -((place + 1) >> 1 << (right.FactorCode & 1)) / 4.0);
                    (toLeft, toRight) = (place & 1) is 1 ? (quieter, 1f) : (1f, quieter);
                }
                for (int i = line; i < line + bands[band]; i++) {
                    lines[GranuleSize + i] = lines[i] * toRight * louder;
                    lines[i] *= toLeft * louder;
                }
            } else if (header.HasMidSide) {
                SplitMidSide(line, bands[band]);
            }
        }
    }

    /// <summary>Turns the strengths of 576 pitches into 18 moments of 32 bands.</summary>
    private void ToBands(Span<float> target, Span<float> overlap, Part? part, bool isSlowest) {
        int kind = part?.BlockKind ?? 0, longBands = part is { IsMixed: true } ? isSlowest ? 4 : 2 : 0, borders = BandCount - 1;
        if (part is { ShortCount: > 0 }) {
            borders = longBands - 1;
            Span<float> rest = target[(longBands * LinesPerBand)..];
            int next = 0;
            for (int band = part.LongCount, line = 0; band < part.LongCount + part.ShortCount; band += 3) {
                int width = part.Bands[band];
                for (int i = 0; i < width; i++, line++) {
                    ordered[next++] = rest[line];
                    ordered[next++] = rest[line + width];
                    ordered[next++] = rest[line + 2 * width];
                }
                line += 2 * width;
            }
            ordered.AsSpan(0, next).CopyTo(rest);
        }
        for (int border = 1; border <= borders; border++) {     // neighbouring bands leak into each other
            for (int i = 0; i < 8; i++) {
                int up = border * LinesPerBand + i, down = border * LinesPerBand - 1 - i;
                (target[up], target[down]) = (target[up] * AliasOwn[i] - target[down] * AliasOther[i], target[up] * AliasOther[i] + target[down] * AliasOwn[i]);
            }
        }
        for (int band = 0; band < BandCount; band++) {
            Span<float> own = target.Slice(band * LinesPerBand, LinesPerBand), memory = overlap.Slice(band * 9, 9);
            if (band >= longBands && kind is ShortBlock) {
                Short(own, memory);
            } else {
                Long(own, memory, band >= longBands && kind is StopBlock ? StopWindow : LongWindow);
            }
            for (int i = 1; band % 2 is 1 && i < LinesPerBand; i += 2) {
                own[i] = -own[i];
            }
        }
    }

    /// <summary>Inverse cosine transform with 18 values, joined with the end of the last one.</summary>
    static void Long(Span<float> values, Span<float> overlap, ReadOnlySpan<float> window) {
        Span<float> even = stackalloc float[9], odd = stackalloc float[9];
        even[0] = -values[0];
        odd[0] = values[17];
        for (int i = 0; i < 4; i++) {
            odd[8 - 2 * i] = values[4 * i + 1] - values[4 * i + 2];
            even[1 + 2 * i] = values[4 * i + 1] + values[4 * i + 2];
            odd[7 - 2 * i] = values[4 * i + 4] - values[4 * i + 3];
            even[2 + 2 * i] = -(values[4 * i + 3] + values[4 * i + 4]);
        }
        Cosine9(even);
        Cosine9(odd);
        for (int i = 0; i < 9; i++) {
            float before = overlap[i], other = i % 2 is 1 ? -odd[i] : odd[i], sum = even[i] * Turns9[9 + i] + other * Turns9[i];
            overlap[i] = even[i] * Turns9[i] - other * Turns9[9 + i];
            values[i] = before * window[i] - sum * window[9 + i];
            values[17 - i] = before * window[9 + i] + sum * window[i];
        }
    }

    static void Cosine9(Span<float> y) {
        float s0 = y[0], s2 = y[2], s4 = y[4], s6 = y[6], s8 = y[8], t0 = s0 + s6 * 0.5f, t4 = (s4 + s2) * 0.93969262f, t2 = (s8 + s2) * 0.76604444f;
        s0 -= s6;
        s6 = (s4 - s8) * 0.17364818f;
        s4 += s8 - s2;
        s2 = s0 - s4 * 0.5f;
        y[4] = s4 + s0;
        s8 = t0 - t2 + s6;
        s0 = t0 - t4 + t2;
        s4 = t0 + t4 - s6;
        float s1 = y[1], s3 = y[3] * 0.86602540f, s5 = y[5], s7 = y[7];
        t0 = (s5 + s1) * 0.98480775f;
        t4 = (s5 - s7) * 0.34202014f;
        t2 = (s1 + s7) * 0.64278761f;
        s1 = (s1 - s5 - s7) * 0.86602540f;
        s5 = t0 - s3 - t2;
        s7 = t4 - s3 - t0;
        s3 = t4 + s3 - t2;
        (y[0], y[1], y[2], y[3]) = (s4 - s7, s2 + s1, s0 - s3, s8 + s5);
        (y[5], y[6], y[7], y[8]) = (s8 - s5, s0 + s3, s2 - s1, s4 + s7);
    }

    /// <summary>Three transforms with 6 values each, one after another, for sudden sounds.</summary>
    static void Short(Span<float> values, Span<float> overlap) {
        Span<float> old = stackalloc float[LinesPerBand];
        values.CopyTo(old);
        overlap[..6].CopyTo(values);
        Short(old, values[6..], overlap[6..]);
        Short(old[1..], values[12..], overlap[6..]);
        Short(old[2..], overlap, overlap[6..]);
    }

    static void Short(ReadOnlySpan<float> x, Span<float> target, Span<float> overlap) {
        Span<float> even = stackalloc float[3], odd = stackalloc float[3];
        Cosine3(-x[0], x[6] + x[3], x[12] + x[9], even);
        Cosine3(x[15], x[12] - x[9], x[6] - x[3], odd);
        odd[1] = -odd[1];
        for (int i = 0; i < 3; i++) {
            float before = overlap[i], sum = even[i] * Turns3[3 + i] + odd[i] * Turns3[i];
            overlap[i] = even[i] * Turns3[i] - odd[i] * Turns3[3 + i];
            target[i] = before * Turns3[2 - i] - sum * Turns3[5 - i];
            target[5 - i] = before * Turns3[5 - i] + sum * Turns3[2 - i];
        }
    }

    static void Cosine3(float x0, float x1, float x2, Span<float> target) {
        float turned = x1 * 0.86602540f, rest = x0 - x2 * 0.5f;
        (target[0], target[1], target[2]) = (rest + turned, x0 + x2, rest - turned);
    }

    /// <summary>Joins the 32 bands of all 18 moments into samples.</summary>
    private void ToSamples(float[][] channels, int start) {
        for (int channel = 0; channel < channels.Length; channel++) {
            for (int moment = 0; moment < LinesPerBand; moment++) {
                Cosine32(lines.AsSpan(channel * GranuleSize + moment));
            }
        }
        filterMemory.CopyTo(filter, 0);
        for (int moment = 0; moment < LinesPerBand; moment += 2) {
            Filter(moment, channels, start + BandCount * moment);
        }
        filter.AsSpan(LinesPerBand * 64, FilterMemory).CopyTo(filterMemory);
    }

    /// <summary>Cosine transform of 32 values that lie 18 apart.</summary>
    static void Cosine32(Span<float> values) {
        Span<float> all = stackalloc float[32];
        for (int i = 0; i < 8; i++) {
            float x0 = values[i * 18], x1 = values[(15 - i) * 18], x2 = values[(16 + i) * 18], x3 = values[(31 - i) * 18];
            float t0 = x0 + x3, t1 = x1 + x2, t2 = (x1 - x2) * CosineFactors[3 * i], t3 = (x0 - x3) * CosineFactors[3 * i + 1];
            all[i] = t0 + t1;
            all[8 + i] = (t0 - t1) * CosineFactors[3 * i + 2];
            all[16 + i] = t3 + t2;
            all[24 + i] = (t3 - t2) * CosineFactors[3 * i + 2];
        }
        for (int i = 0; i < 4; i++) {
            Span<float> x = all.Slice(8 * i, 8);
            float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7], xt = x0 - x7;
            x0 += x7;
            x7 = x1 - x6;
            x1 += x6;
            x6 = x2 - x5;
            x2 += x5;
            x5 = x3 - x4;
            x3 += x4;
            x4 = x0 - x3;
            x0 += x3;
            x3 = x1 - x2;
            x1 += x2;
            x[0] = x0 + x1;
            x[4] = (x0 - x1) * 0.70710677f;
            x5 += x6;
            x6 = (x6 + x7) * 0.70710677f;
            x7 += xt;
            x3 = (x3 + x4) * 0.70710677f;
            x5 -= x7 * 0.198912367f;                            // turns by an eighth of pi
            x7 += x5 * 0.382683432f;
            x5 -= x7 * 0.198912367f;
            x0 = xt - x6;
            xt += x6;
            x[1] = (xt + x7) * 0.50979561f;
            x[2] = (x4 + x3) * 0.54119611f;
            x[3] = (x0 - x5) * 0.60134488f;
            x[5] = (x0 + x5) * 0.89997619f;
            x[6] = (x4 - x3) * 1.30656302f;
            x[7] = (xt - x7) * 2.56291556f;
        }
        for (int i = 0; i < 8; i++) {
            float next1 = i < 7 ? all[8 + i + 1] : 0, next2 = i < 7 ? all[16 + i + 1] : 0, next3 = i < 7 ? all[24 + i + 1] : 0;
            values[4 * i * 18] = all[i];
            values[(4 * i + 1) * 18] = all[16 + i] + all[24 + i] + next3;
            values[(4 * i + 2) * 18] = all[8 + i] + next1;
            values[(4 * i + 3) * 18] = next2 + all[24 + i] + next3;
        }
    }

    /// <summary>Weighs the last 16 moments and writes 64 samples per channel, two moments at once. Four neighbours hold both channels for both moments.</summary>
    private void Filter(int moment, float[][] channels, int start) {
        ReadOnlySpan<float> left = lines.AsSpan(moment), right = lines.AsSpan(moment + (channels.Length - 1) * GranuleSize);
        Span<float> memory = filter;
        int current = moment * 64 + FilterMemory;
        Span<float> both = memory[current..];
        (both[60], both[61], both[62], both[63]) = (left[18 * 16], right[18 * 16], left[0], right[0]);
        (both[124], both[125], both[126], both[127]) = (left[1 + 18 * 16], right[1 + 18 * 16], left[1], right[1]);
        for (int channel = 0; channel < channels.Length; channel++) {
            Middle(memory[(moment * 64 + 60 + channel)..], channels[channel].AsSpan(start));
            Middle(memory[(moment * 64 + 124 + channel)..], channels[channel].AsSpan(start + 32));
        }
        int weight = 0;
        for (int i = 14; i >= 0; i--) {
            int place = current + 4 * i, high = 18 * (31 - i), low = 18 * (1 + i);
            (memory[place], memory[place + 1], memory[place + 2], memory[place + 3]) = (left[high], right[high], left[1 + high], right[1 + high]);
            (memory[place + 64], memory[place + 65]) = (left[1 + low], right[1 + low]);
            (memory[place - 62], memory[place - 61]) = (left[low], right[low]);
            Vector128<float> a = Vector128<float>.Zero, b = Vector128<float>.Zero;
            for (int back = 0; back < 8; back++) {
                float first = Window[weight++], second = Window[weight++];
                Vector128<float> newer = Vector128.Create<float>(memory.Slice(place - 64 * back, 4)), older = Vector128.Create<float>(memory.Slice(place - 64 * (15 - back), 4));
                b += newer * second + older * first;
                Vector128<float> part = newer * first - older * second;
                a = back % 2 is 0 ? a + part : a - part;
            }
            for (int channel = 0; channel < channels.Length; channel++) {
                Span<float> target = channels[channel].AsSpan(start, 64);
                target[15 - i] = Scaled(a.GetElement(channel));
                target[17 + i] = Scaled(b.GetElement(channel));
                target[47 - i] = Scaled(a.GetElement(2 + channel));
                target[49 + i] = Scaled(b.GetElement(2 + channel));
            }
        }
    }

    /// <summary>The first and the middle one of 32 samples, which need fewer weights.</summary>
    static void Middle(ReadOnlySpan<float> z, Span<float> target) {
        target[0] = Scaled((z[14 * 64] - z[0]) * 29 + (z[64] + z[13 * 64]) * 213 + (z[12 * 64] - z[2 * 64]) * 459 + (z[3 * 64] + z[11 * 64]) * 2037
            + (z[10 * 64] - z[4 * 64]) * 5153 + (z[5 * 64] + z[9 * 64]) * 6574 + (z[8 * 64] - z[6 * 64]) * 37489 + z[7 * 64] * 75038);
        target[16] = Scaled(z[2 + 14 * 64] * 104 + z[2 + 12 * 64] * 1567 + z[2 + 10 * 64] * 9727 + z[2 + 8 * 64] * 64019 + z[2 + 6 * 64] * -9975 + z[2 + 4 * 64] * -45 + z[2 + 2 * 64] * 146 + z[2] * -5);
    }

    static float Scaled(float value) => Math.Clamp(value / 32768, -1, 1);

    /// <summary>Reads bits from the highest to the lowest. The bytes must end with some spare ones.</summary>
    ref struct Bits(ReadOnlySpan<byte> bytes) {
        private readonly ReadOnlySpan<byte> bytes = bytes;

        /// <summary>Number of bits read so far.</summary>
        public int Position { get; set; }

        /// <summary>At least the next 57 bits, from the top.</summary>
        public readonly ulong Ahead => BinaryPrimitives.ReadUInt64BigEndian(bytes[(Position >> 3)..]) << (Position & 7);

        public int Read(int count) {
            int value = count is 0 ? 0 : (int) (Ahead >> (64 - count));
            Position += count;
            return value;
        }
    }
}

/// <summary>Finds tags with title and artist around the sound.</summary>
static class AudioTags {
    /// <summary>Bytes of all ID3 tags in front.</summary>
    public static int Length(ReadOnlySpan<byte> file) {
        int position = 0;
        while (file.Length - position >= 10 && file[position..].StartsWith("ID3"u8)) {
            ReadOnlySpan<byte> tag = file[position..];
            long length = 10 + ((tag[6] & 127) << 21 | (tag[7] & 127) << 14 | (tag[8] & 127) << 7 | tag[9] & 127) + ((tag[5] & 16) is not 0 ? 10 : 0);
            position = (int) Math.Min(position + length, file.Length);
        }
        return position;
    }

    /// <summary>Bytes of the ID3 and APE tags at the end.</summary>
    public static int EndLength(ReadOnlySpan<byte> file) {
        int length = file.Length >= 128 && file[^128..].StartsWith("TAG"u8) ? 128 : 0;
        ReadOnlySpan<byte> rest = file[..^length];
        if (rest.Length >= 32 && rest[^32..].StartsWith("APETAGEX"u8)) {
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(rest[^20..]) + ((rest[^9] & 128) is not 0 ? 32u : 0);
            length += (int) Math.Min(size, (uint) rest.Length);
        }
        return length;
    }
}
