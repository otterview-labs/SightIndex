<script setup lang="ts">
import { nextTick, ref, useTemplateRef, watch } from "vue";
import { RouterLink, useRoute } from "vue-router";

import { chat as chatApi, images } from "@/api/client";
import type { ChatResponse } from "@/api/types";
import ChatResults, { type ChatResultItem } from "@/components/ChatResults.vue";
import AttendanceConditions from "@/components/AttendanceConditions.vue";
import FileField from "@/components/FileField.vue";
import { useToast } from "@/composables/useToast";

interface PersonChoice {
  id: string;
  name: string;
  department?: string | null;
  employee_no?: string | null;
}

interface PersonSelection {
  question: string;
  imageId: string | null;
  choices: PersonChoice[];
}

interface ChatMessage {
  id: number;
  role: "system" | "user" | "assistant";
  text: string;
  results?: ChatResultItem[];
  selection?: PersonSelection;
  personId?: string;
  attendance?: {person:string; scope:string; intent:"earliest"|"latest"; record?:ChatResultItem; imageId:string|null};
  cropSelection?: { question: string; imageId: string | null; choices: { id: string; crop_url: string }[] };
}

const PROMPTS = [
  "今天有多少人？",
  "人脸库有多少人？",
  "最近识别到谁？",
  "找黑色上衣并且背包的人",
  "这张图片里的人脸是谁？",
  "这张图里有什么？",
  "找和这张图片相似的场景",
  "找这个人",
  "读这张图的车牌",
  "现在有几个视频流在运行？",
  "张三今天几点上班？",
  "张三今天在哪？",
];

const { showError } = useToast();

const logEl = useTemplateRef<HTMLDivElement>("logEl");
const messages = ref<ChatMessage[]>([
  {
    id: 0,
    role: "system",
    text: "当前支持统计问答、人员查询和结构化标签检索；人体 ReID 与人脸向量用于身份关联。",
  },
]);
const draft = ref("");
const sending = ref(false);
const uploading = ref(false);
const uploadResult = ref("");
const uploadFile = ref<File | null>(null);
const messageInput = useTemplateRef<HTMLInputElement>("messageInput");

const isPrimer = ref(true);
const lastImageId = ref<string | null>(null);

let nextMessageId = 1;

async function append(
  role: ChatMessage["role"],
  text: string,
  results?: ChatResultItem[],
  selection?: PersonSelection,
  personId?: string,
) {
  if (role !== "system") isPrimer.value = false;
  messages.value.push({ id: nextMessageId++, role, text, results, selection, personId });
  await nextTick();
  if (logEl.value) logEl.value.scrollTop = logEl.value.scrollHeight;
}

async function ask(question: string, imageId: string | null, selectedPersonId?: string, selectedCropId?: string) {
  const response: ChatResponse = await chatApi.ask({
    message: question,
    context: {
      last_image_id: imageId,
      ...(selectedPersonId ? { selected_person_id: selectedPersonId } : {}),
      ...(selectedCropId ? { selected_crop_id: selectedCropId } : {}),
    },
  });
  const data = response.data as {
    items?: ChatResultItem[];
    person_choices?: PersonChoice[];
    crop_choices?: { id: string; crop_url: string }[];
    person?: { id?: string; name?: string };
    time_scope?: string; selected_appearance?: ChatResultItem;
  };
  const choices = data?.person_choices;
  await append(
    "assistant",
    response.answer,
    Array.isArray(data?.items) ? data.items : [],
    Array.isArray(choices) && choices.length ? { question, imageId, choices } : undefined,
    data?.person?.id,
  );
  const message = messages.value[messages.value.length-1];
  const intent = response.tool_params?.intent;
  if (response.tool_name === "person_attendance" && (intent === "earliest" || intent === "latest") && data?.person?.name && data.time_scope) {
    message.attendance = {person:data.person.name, scope:data.time_scope, intent, record:data.selected_appearance, imageId};
    const selected = data.selected_appearance;
    if(selected?.crop_id) message.results = message.results?.filter(r => r.crop_id !== selected.crop_id);
  }
  if (data?.crop_choices?.length) {
    messages.value[messages.value.length - 1].cropSelection = {
      question, imageId, choices: data.crop_choices,
    };
  }
}

async function send() {
  const question = draft.value.trim();
  if (!question || sending.value) return;
  sending.value = true;
  draft.value = "";
  const imageId = lastImageId.value;
  try {
    await append("user", question);
    await ask(question, imageId);
  } catch (error) {
    await append("assistant", "请求失败，请检查后端服务。");
    showError(error);
  } finally {
    sending.value = false;
  }
}

async function reviseAttendance(message: ChatMessage, question: string, samePerson: boolean) {
  if (sending.value || !message.attendance) return;
  sending.value = true;
  try {
    await append("user",question);
    await ask(question, message.attendance.imageId, samePerson ? message.personId : undefined);
  } catch(error) { showError(error); } finally { sending.value = false; }
}
const route=useRoute();
watch(() => route.query.q, q => {
  if(typeof q === "string" && q.trim() && !sending.value){draft.value=q;void send();}
},{immediate:true});

async function selectPerson(message: ChatMessage, person: PersonChoice) {
  const selection = message.selection;
  if (!selection || sending.value) return;
  sending.value = true;
  try {
    await ask(selection.question, selection.imageId, person.id);
    message.selection = undefined;
  } catch (error) {
    showError(error);
  } finally {
    sending.value = false;
  }
}

async function selectCrop(message: ChatMessage, cropId: string) {
  const selection = message.cropSelection;
  if (!selection || sending.value) return;
  sending.value = true;
  try { await ask(selection.question, selection.imageId, undefined, cropId); }
  catch (error) { showError(error); }
  finally { sending.value = false; }
}

async function upload() {
  const file = uploadFile.value;
  if (!file || uploading.value) return;
  await append("user", `上传图片：${file.name}`);
  uploading.value = true;
  uploadResult.value = "上传中...";
  try {
    const body = new FormData();
    body.set("file", file);
    const image = await images.upload(body);
    lastImageId.value = image.id;
    uploadResult.value = "检测中...";
    const crops = await images.process(image.id);
    const results: ChatResultItem[] = [
      {
        image_id: image.id,
        image_url: image.thumbnail_url || image.image_url,
        title: "原图",
        created_at: image.created_at,
      },
      ...crops.map((crop) => ({
        crop_id: crop.id,
        image_id: crop.image_id,
        crop_url: crop.crop_url,
        title: "裁剪",
        captured_at: crop.captured_at || crop.created_at,
      })),
    ];
    await append(
      "assistant",
      `图片已上传并处理，生成 ${crops.length} 个裁剪候选。可以继续问“找和刚才图片相似的人”或“最近识别到谁？”。`,
      results,
    );
    uploadResult.value = `已入库 ${crops.length} 个裁剪候选`;
    uploadFile.value = null;
  } catch (error) {
    await append("assistant", "图片上传或处理失败，请检查图片格式和后端服务。");
    uploadResult.value = "处理失败";
    showError(error);
  } finally {
    uploading.value = false;
  }
}

function usePrompt(prompt: string) {
  draft.value = prompt;
  messageInput.value?.focus();
}
</script>

<template>
  <main class="page-workspace page-shell chat-workspace">
    <section class="panel chat-main" aria-labelledby="chatTitle">
      <div class="section-head">
        <div>
          <h2 id="chatTitle">对话记录</h2>
        </div>
      </div>

      <div ref="logEl" class="chat-log chat-log-large" :class="{ 'is-primer': isPrimer }">
        <div
          v-for="message in messages"
          :key="message.id"
          class="message"
          :class="[message.role, { 'has-results': message.results?.length }]"
        >
          <div class="message-text">{{ message.text }}</div>
          <div v-if="message.selection" class="prompt-list person-choices" aria-label="选择人员">
            <button
              v-for="person in message.selection.choices"
              :key="person.id"
              type="button"
              :disabled="sending"
              @click="selectPerson(message, person)"
            >
              {{ [person.name, person.department, person.employee_no].filter(Boolean).join(" · ") }}
            </button>
          </div>
          <div v-if="message.cropSelection" class="crop-selection" aria-label="选择要查找的人物">
            <button v-for="crop in message.cropSelection.choices" :key="crop.id" type="button" :disabled="sending" @click="selectCrop(message, crop.id)">
              <img :src="crop.crop_url" alt="点选这个人" style="max-width: 100px; max-height: 140px" />
              查找这个人
            </button>
          </div>
          <AttendanceConditions v-if="message.attendance" v-bind="message.attendance" :busy="sending" @search="(q, same) => reviseAttendance(message,q,same)" />
          <ChatResults v-if="message.results?.length" :items="message.results" />
          <RouterLink
            v-if="message.personId"
            class="chat-person-link"
            :to="{ name: 'faces', query: { person_id: message.personId } }"
          >查看人员档案 →</RouterLink>
        </div>
      </div>

      <form class="chat-form-large" @submit.prevent="send">
        <input
          ref="messageInput"
          v-model="draft"
          name="message"
          placeholder="找和刚才图片相似的人；张三今天在哪？"
          required
        />
        <button class="button primary" type="submit" :disabled="sending">
          {{ sending ? "发送中" : "发送" }}
        </button>
      </form>
    </section>

    <aside class="panel chat-context">
      <form class="form-grid chat-upload-form" @submit.prevent="upload">
        <div class="section-head compact">
          <div>
            <h2>图片入库</h2>
            <p>检测人形并生成识别事件</p>
          </div>
        </div>
        <FileField v-model="uploadFile" label="图片" accept="image/*" required />
        <button class="button primary wide" type="submit" :disabled="uploading">
          {{ uploading ? "处理中" : "上传并处理" }}
        </button>
        <div class="upload-result">{{ uploadResult }}</div>
      </form>

      <div class="section-head compact">
        <div>
          <h2>快捷问题</h2>
        </div>
      </div>
      <div class="prompt-list">
        <button v-for="prompt in PROMPTS" :key="prompt" type="button" @click="usePrompt(prompt)">
          {{ prompt === "找和刚才图片相似的人" ? "找相似图片" : prompt }}
        </button>
      </div>
    </aside>
  </main>
</template>

<style scoped>
.person-choices {
  margin-top: 0.5rem;
}

.chat-log-large {
  scroll-behavior: smooth;
}
</style>
