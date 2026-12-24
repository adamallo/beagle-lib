// Optional JNI companion for BEAST X's existing beagle.BeagleJNIImpl binding.
#include <jni.h>
#include "libhmsbeagle/beagle.h"

// The plugin passes the live host object on every call. The object stays reachable
// through the call and its original binding retains responsibility for finalization.
static int instanceId(JNIEnv* env, jobject host) {
    jclass binding = env->FindClass("beagle/BeagleJNIImpl");
    if (!binding)
        return BEAGLE_ERROR_GENERAL;
    jfieldID field = env->GetFieldID(binding, "instance", "I");
    return field ? env->GetIntField(host, field) : BEAGLE_ERROR_GENERAL;
}

extern "C" {

// Match the companion's compiled interface to the core and the selected CPU plugin.
JNIEXPORT jint JNICALL Java_dr_evomodel_phyfum_JointPartials_capabilities(
        JNIEnv* env, jclass, jobject host) {
    const int id = instanceId(env, host);
    if (id < 0)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    const int version = beagleGetJointPartialsCapabilities(id);
    if (version >= 0 && version != BEAGLE_JOINT_PARTIALS_VERSION)
        return BEAGLE_ERROR_NO_IMPLEMENTATION;
    return version;
}

// Check array lengths here before the C API can dereference any entry.
JNIEXPORT jint JNICALL Java_dr_evomodel_phyfum_JointPartials_setTable(
        JNIEnv* env, jclass, jobject host, jint index, jintArray offsets, jintArray left,
        jintArray right, jdoubleArray probabilities) {
    const int id = instanceId(env, host);
    if (id < 0)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    if (!offsets || !left || !right || !probabilities)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    const int states = env->GetArrayLength(offsets) - 1;
    const int entries = env->GetArrayLength(probabilities);
    if (states < 1 || entries < states || env->GetArrayLength(left) != entries ||
        env->GetArrayLength(right) != entries)
        return BEAGLE_ERROR_OUT_OF_RANGE;

    jint* rows = env->GetIntArrayElements(offsets, nullptr);
    jint* a = rows ? env->GetIntArrayElements(left, nullptr) : nullptr;
    jint* b = a ? env->GetIntArrayElements(right, nullptr) : nullptr;
    jdouble* weights = b ? env->GetDoubleArrayElements(probabilities, nullptr) : nullptr;
    int status = BEAGLE_ERROR_OUT_OF_MEMORY;
    if (weights)
        status = beagleSetJointTransitionTable(id, index, states, reinterpret_cast<const int*>(rows),
                reinterpret_cast<const int*>(a), reinterpret_cast<const int*>(b), weights, entries);
    if (weights) env->ReleaseDoubleArrayElements(probabilities, weights, JNI_ABORT);
    if (b) env->ReleaseIntArrayElements(right, b, JNI_ABORT);
    if (a) env->ReleaseIntArrayElements(left, a, JNI_ABORT);
    if (rows) env->ReleaseIntArrayElements(offsets, rows, JNI_ABORT);
    return status;
}

// Dispatch the active prefix of the operation array. Child and parent partials stay native.
JNIEXPORT jint JNICALL Java_dr_evomodel_phyfum_JointPartials_update(
        JNIEnv* env, jclass, jobject host, jintArray operations, jint count,
        jint cumulative, jint table, jboolean partitioned) {
    const int id = instanceId(env, host);
    if (id < 0)
        return BEAGLE_ERROR_UNINITIALIZED_INSTANCE;
    const int width = partitioned ? BEAGLE_PARTITION_OP_COUNT : BEAGLE_OP_COUNT;
    if (!operations || count < 0 || count > env->GetArrayLength(operations) / width)
        return BEAGLE_ERROR_OUT_OF_RANGE;
    jint* ops = env->GetIntArrayElements(operations, nullptr);
    if (!ops)
        return BEAGLE_ERROR_OUT_OF_MEMORY;
    int status = partitioned
        ? beagleUpdateJointPartialsByPartition(id, reinterpret_cast<BeagleOperationByPartition*>(ops), count, table)
        : beagleUpdateJointPartials(id, reinterpret_cast<BeagleOperation*>(ops), count, cumulative, table);
    env->ReleaseIntArrayElements(operations, ops, JNI_ABORT);
    return status;
}

} // extern "C"
